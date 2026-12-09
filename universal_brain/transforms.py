# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Event transforms of the pretraining configs: the NeuralBench test data held out
(:class:`MarkTestStimuli`, :class:`MarkSiblingTest`, :class:`PretrainSpans`, see
:mod:`.neuralbench_holdout`) and the study-specific steps of the configs."""

import copy
import logging
import typing as tp
from pathlib import PurePath

import neuralbench.transforms  # noqa: F401  (registers PredefinedSplit, SimilaritySplit)
import neuralset as ns
import numpy as np
import pandas as pd
from neuralset.events import etypes
from neuralset.events.transforms import ChunkEvents, EventsTransform

logger = logging.getLogger(__name__)


class TestWindow(etypes.Event):
    """The stretch of a recording that NeuralBench reads around a test trigger."""


class PretrainSpan(etypes.Event):
    """A stretch of a recording that pretraining windows may cover."""


class DropSharedSubjects(EventsTransform):
    """Drop the events of the subjects who also have recordings in ``studies``.

    Subjects are matched on their ID without the study prefix, so ``studies``
    must share the subject IDs of the events, as the subsets of one corpus do.

    ``study_versions`` follows the study classes' versions for cache invalidation.
    """

    studies: tuple[str, ...]
    path: str
    study_versions: dict[str, str] | None = None

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        self.study_versions = {
            name: ns.Study(name=name, path=self.path).version for name in self.studies
        }

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        shared = {
            timeline["subject"]
            for name in self.studies
            for timeline in ns.Study(name=name, path=self.path).iter_timelines()
        }
        subjects = events.subject.str.split("/", n=1).str[1]
        dropped = subjects.isin(shared)
        logger.info(
            "Dropping %d of %d subjects shared with %s",
            subjects[dropped].nunique(),
            subjects.nunique(),
            ", ".join(self.studies),
        )
        return events.loc[~dropped]


def _test_runs(triggers: pd.DataFrame) -> dict[str, np.ndarray]:
    """Per timeline, the ``(n, 2)`` spans of consecutive test triggers."""
    runs: dict[str, np.ndarray] = {}
    for timeline, df in triggers.groupby("timeline", sort=False):
        df = df.sort_values("start", kind="stable")
        test = (df.split == "test").to_numpy()
        if not test.any():
            continue
        run = np.cumsum(np.r_[True, test[1:] != test[:-1]])
        starts = df.start.to_numpy()
        stops = starts + df.duration.to_numpy()
        runs[timeline] = np.array(
            [
                (starts[run == r].min(), stops[run == r].max())
                for r in np.unique(run[test])
            ]
        )
    return runs


def _rows(labeled: pd.DataFrame) -> np.ndarray:
    """The positions in the input events of the ``labeled`` rows, but for the rows
    the split steps added (e.g. NeuralBench's ``SpeechSegment`` triggers)."""
    return labeled._row.dropna().to_numpy(dtype=int)


def _union(events: pd.DataFrame) -> np.ndarray:
    """Sorted ``(n, 2)`` union of the ``[start, start + duration]`` of ``events``."""
    order = np.argsort(events.start.to_numpy(), kind="stable")
    starts = events.start.to_numpy()[order]
    stops = starts + events.duration.to_numpy()[order]
    spans: list[list[float]] = []
    for start, stop in zip(starts, stops):
        if spans and start <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], stop)
        else:
            spans.append([start, stop])
    return np.array(spans, dtype=float).reshape(-1, 2)


def _within(events: pd.DataFrame, runs: dict[str, np.ndarray]) -> np.ndarray:
    """Whether the midpoint of each event falls in a run of its timeline."""
    inside = np.zeros(len(events), dtype=bool)
    mids = (events.start + events.duration / 2).to_numpy()
    for timeline, rows in events.groupby("timeline", sort=False).indices.items():
        spans = runs.get(timeline)
        if spans is None:
            continue
        idx = np.searchsorted(spans[:, 0], mids[rows], side="right") - 1
        inside[rows] = (idx >= 0) & (mids[rows] <= spans[idx.clip(0), 1])
    return inside


class MarkTestStimuli(EventsTransform):
    """Mark the events that a NeuralBench test split holds out.

    ``steps`` are the steps of a NeuralBench task that define its split (its
    filters, then its split step, as in the task config). They run on a copy of
    the events, so the split is the benchmark's while no event is dropped here.

    When the split holds out whole subjects (no subject has both test and other
    ``trigger`` events, as with ``split_by="subject"``), ``column`` is set to
    ``"test"`` on every event of the test subjects, their recordings included.
    Otherwise it is set on:

    - the test ``trigger`` events, and every event sharing their value of the
      split's ``split_by`` column (e.g. the Words of a sentence whose Keystrokes
      are in the test split);
    - the ``contained`` events centred in a run of consecutive test triggers
      (e.g. the Words of a test Sentence);
    - the parts of the ``splittable`` events without a ``split_by`` value that
      span test triggers (e.g. the Audio of a whole story): these events are cut
      where test and other triggers meet
      (:class:`~neuralset.events.transforms.ChunkEvents`), and the pieces
      shorter than ``min_duration`` are dropped.

    The recordings (``MneRaw``, ``Fmri``) are marked only with their test subject,
    not for sharing a ``split_by`` value (e.g. the movie of a Wang2024Brain session).

    Triggers that the steps add (e.g. the speech segments of a task) are not
    events to mark themselves, only through what they contain and span.

    ``match`` columns identify the stimuli where the steps rewrite the split key
    or drop events: every event sharing a ``match`` value of a test trigger is
    marked too (e.g. Nieuwland's ``sentence``, at the sites NeuralBench leaves
    out).

    A ``QueryEvents`` on ``column`` then removes them: the test stimuli, whose
    recordings stay, and the test subjects. ``column`` keeps earlier marks, so
    the splits of several tasks can be marked before one removal.

    ``window``, the ``(start, duration)`` of the NeuralBench segments around each
    trigger (``duration=None``: as long as the trigger), also holds out the
    recordings around test stimuli: one unmarked ``TestWindow`` event per test
    trigger covers what NeuralBench reads for it, for :class:`PretrainSpans`. With
    a ``stride``, the window runs to the end of the last segment of the trigger
    (``stride_drop_incomplete``: the last one within the trigger).

    ``holdout_valid``: a split by subject holds out its validation subjects too.
    """

    steps: dict[str, ns.Step]
    trigger: str
    contained: tuple[str, ...] = ("Word", "Image")
    splittable: tuple[str, ...] = ("Audio", "Video")
    min_duration: float = 0.5
    column: str = "neuralbench_split"
    match: tuple[str, ...] = ()
    window: tuple[float, float | None] | None = None
    stride: float | None = None
    stride_drop_incomplete: bool = True
    holdout_valid: bool = False
    uncut: bool = False  # the steps read the events earlier marks cut whole

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        if "split" not in self.steps:
            raise ValueError(f"No split step in {list(self.steps)}")

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        # the split steps see the index NeuralBench gives them (study indices repeat
        # across timelines), and rows are matched back by position
        rows = np.arange(len(events))
        if self.uncut and "neuralbench_cut" in events.columns:  # not their pieces
            rows = rows[events.neuralbench_cut.isna().to_numpy()]
        labeled = events.iloc[rows].assign(_row=rows)
        for step in self.steps.values():
            labeled = step._run(labeled)  # type: ignore[attr-defined]
        if "_row" not in labeled.columns:
            raise ValueError(f"The steps {list(self.steps)} dropped the row positions")
        triggers = labeled.loc[labeled.type == self.trigger]
        test = triggers.loc[triggers.split == "test"]
        events = events.reset_index(drop=True)
        if self.column not in events.columns:
            events[self.column] = None
        if test.empty:
            logger.warning("No test %s in %s", self.trigger, list(self.steps))
            return events
        splits_subjects = self._splits_subjects(triggers)
        if splits_subjects and self.holdout_valid:
            test = triggers.loc[triggers.split.isin(["test", "val"])]
        marked = np.zeros(len(events), dtype=bool)
        marked[_rows(test)] = True
        key = getattr(self.steps["split"], "split_by", None)
        if splits_subjects:
            # every subject is wholly in or out of the test split (split_by subject,
            # a PredefinedSplit on subjects...): their recordings are held out
            key = "subject"
            subjects = set(test.subject)
            logger.info(
                "Holding out the %d test subjects of %s (%d timelines)",
                len(subjects),
                list(self.steps),
                events.loc[events.subject.isin(subjects), "timeline"].nunique(),
            )
        if key is not None and key in labeled.columns:
            test_keys = set(test[key].dropna())
            shared = labeled[key].isin(test_keys)
            kept = np.zeros(len(events), dtype=bool)  # recordings out of the stimuli
            if not splits_subjects:
                recordings = ns.events.EventTypesHelper(("MneRaw", "Fmri")).names
                shared &= ~labeled.type.isin(recordings)
                kept = events.type.isin(recordings).to_numpy()
            marked[_rows(labeled.loc[shared])] = True
            # events the steps dropped share the test keys only if the steps kept
            # the key as it was (Nieuwland's sequence_id, for one, is recomputed)
            if key in events.columns and self._same_key(events, labeled, key):
                marked |= events[key].isin(test_keys).to_numpy() & ~kept
        for column in self.match:
            marked |= events[column].isin(set(test[column].dropna())).to_numpy()
        runs = _test_runs(triggers)
        marked |= events.type.isin(self.contained).to_numpy() & _within(events, runs)
        # the windows of earlier marks hold the recordings out: never removed
        marked &= (events.type != "TestWindow").to_numpy()
        events.loc[marked, self.column] = "test"
        to_cut = events.type.isin(self.splittable) & (events[self.column] != "test")
        if key is not None and key in events.columns:
            to_cut &= events[key].isna()
        to_cut &= self._spans_test(events, test)
        # the recordings of test subjects are held out whole
        windows = None if splits_subjects else self._test_windows(test)
        if not to_cut.any():
            if windows is None:
                return events
            return pd.concat([events, windows], ignore_index=True)
        # the labels as TestWindows: the trigger may be of a type to cut itself (a
        # task's chunks of the Kinematics or Video it splits), which ChunkEvents would
        # take for unlabelled events
        labels = triggers.reset_index(drop=True).assign(type="TestWindow")
        labels = labels.assign(split=np.where(labels.split == "test", "test", "kept"))
        pieces = []
        for event_type in events.loc[to_cut, "type"].unique():
            chunker = ChunkEvents(
                event_type_to_chunk=event_type,
                event_type_to_split_by="TestWindow",
                min_duration=self.min_duration,
                allow_sample_leakage=True,
            )
            selected = events.loc[to_cut & (events.type == event_type)]
            chunked = chunker._run(pd.concat([labels, selected]))
            pieces.append(chunked.loc[chunked.type == event_type])
        # without the columns the labels bring from the split steps (e.g. a split
        # key), which the next steps of a chain would create again, but with those
        # of the pieces (their offset in the file)
        cut = pd.concat(pieces, ignore_index=True)
        cut = cut.drop(columns=labels.columns.difference(events.columns))
        cut.loc[self._spans_test(cut, test), self.column] = "test"
        logger.info(
            "Cut %d %s events at the test %s events: %d pieces, %d held out",
            int(to_cut.sum()),
            "/".join(self.splittable),
            self.trigger,
            len(cut),
            int((cut[self.column] == "test").sum()),
        )
        whole = None
        if self.uncut:  # pieces tagged; the whole events kept for the next marks, as test
            cut["neuralbench_cut"] = True
            whole = events.loc[to_cut].assign(**{self.column: "test"})
        return pd.concat([events.loc[~to_cut], cut, whole, windows], ignore_index=True)

    def _test_windows(self, test: pd.DataFrame) -> pd.DataFrame | None:
        """One ``TestWindow`` per test trigger if ``window`` is set (pd.concat skips
        None)."""
        if self.window is None:
            return None
        offset, duration = self.window
        starts = test.start.to_numpy() + offset
        trigger_stops = (test.start + test.duration).to_numpy()
        lengths = test.duration.to_numpy() if duration is None else duration
        stops = starts + lengths
        if self.stride is not None:
            # up to the end of the last strided segment, counted as in neuralset's
            # _window_counts: within the trigger, or the first to outlast it
            if self.stride_drop_incomplete:
                ratio = (trigger_stops - lengths - starts) / self.stride
                n = np.floor(ratio + 1e-9) + 1
            else:
                n = np.ceil((trigger_stops - starts) / self.stride - 1e-9)
            stops = starts + (n.clip(1) - 1) * self.stride + lengths
        columns = [c for c in ("timeline", "subject", "study") if c in test.columns]
        windows = test[columns].reset_index(drop=True)
        windows = windows.assign(type="TestWindow", start=starts, duration=stops - starts)
        held_out = sum(
            np.diff(_union(df), axis=1).sum()
            for _, df in windows.groupby("timeline", sort=False)
        )
        logger.info(
            "Holding out the recordings around %d test %s events (%.0f s)",
            len(windows),
            self.trigger,
            held_out,
        )
        return windows

    @staticmethod
    def _same_key(events: pd.DataFrame, labeled: pd.DataFrame, key: str) -> bool:
        """Whether the split steps left the ``key`` values of the events as they
        were (compared as strings, so that int / float ids match)."""

        def as_text(value: tp.Any) -> str | None:
            return (
                None if pd.api.types.is_scalar(value) and pd.isna(value) else str(value)
            )

        before = events[key].to_numpy()[_rows(labeled)]
        after = labeled.loc[labeled._row.notna(), key].to_numpy()
        return all(as_text(x) == as_text(y) for x, y in zip(before, after))

    @staticmethod
    def _splits_subjects(triggers: pd.DataFrame) -> bool:
        """Whether the split holds out whole subjects: there are test and other
        triggers, and no subject has both."""
        if "subject" not in triggers.columns:
            return False
        is_test = triggers.split == "test"
        if is_test.all() or not is_test.any():
            return False
        return bool((is_test.groupby(triggers.subject).nunique() == 1).all())

    @staticmethod
    def _spans_test(events: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        """Whether each event holds the midpoint of a test trigger of its timeline."""
        mids = (test.start + test.duration / 2).groupby(test.timeline, sort=False)
        times = {timeline: np.sort(m.to_numpy()) for timeline, m in mids}
        out = np.zeros(len(events), dtype=bool)
        starts = events.start.to_numpy()
        stops = starts + events.duration.to_numpy()
        for timeline, rows in events.groupby("timeline", sort=False).indices.items():
            if timeline not in times:
                continue
            first = np.searchsorted(times[timeline], starts[rows], side="left")
            ok = first < len(times[timeline])
            out[rows[ok]] = times[timeline][first[ok]] < stops[rows[ok]]
        return out


class UnitSplit(EventsTransform):
    """``split`` of ``test`` on the events whose ``(participant, column)`` pair is one of
    ``units``, ``train`` elsewhere: the test stimuli of some participants, for
    :class:`MarkTestStimuli` (see :class:`MarkSiblingTest`). Participants are their ID
    without the study prefix, as integers with ``numeric_ids``."""

    column: str
    units: tuple[tuple[str, str], ...]
    numeric_ids: bool = False
    #: compare ``column`` values by file stem (see :func:`_key_value`)
    stems: bool = False

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        units = set(self.units)
        subjects = _participants(events.subject, self.numeric_ids)
        if self.column in events.columns:
            values = events[self.column]
        else:
            values = pd.Series(None, index=events.index)
        test = [
            not pd.isna(value) and (sid, _key_value(value, self.stems)) in units
            for sid, value in zip(subjects, values)
        ]
        return events.assign(split=np.where(test, "test", "train"))


def _key_value(value: tp.Any, stems: bool = False) -> str:
    """The string a stimulus key value is compared by: with ``stems``, its file stem
    (folder and extension removed), so that one stimulus file stored under two paths
    matches."""
    return PurePath(str(value)).stem if stems else str(value)


class StemSplit(EventsTransform):
    """``split`` of ``test`` on the events whose ``column`` file stem (folder and
    extension removed) is one of ``stems``, ``train`` elsewhere: NeuralBench test stimuli
    that a study shows under its own file names, for :class:`MarkTestStimuli` (see
    ``neuralbench_holdout.SHARED_TEST_STIMULI``)."""

    stems: tuple[str, ...]
    column: str = "filepath"

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        stems = set(self.stems)
        values = events.get(self.column, pd.Series(None, index=events.index))
        test = [not pd.isna(v) and _key_value(v, stems=True) in stems for v in values]
        return events.assign(split=np.where(test, "test", "train"))


def _participants(subjects: pd.Series, numeric_ids: bool = False) -> pd.Series:
    """Participant IDs without the study prefix, as integers with ``numeric_ids``."""
    ids = subjects.astype(str).str.split("/", n=1).str[-1]
    if numeric_ids:
        ids = ids.map(lambda sid: str(int(sid)) if sid.isdigit() else sid)
    return ids


#: The ``MarkTestStimuli`` options a ``MarkSiblingTest`` passes on (holdout_valid: by
#: participant only)
_MARK_OPTIONS = (
    "contained",
    "splittable",
    "min_duration",
    "column",
    "match",
    "window",
    "stride",
    "stride_drop_incomplete",
    "uncut",
)
#: The labelled triggers of the siblings already loaded in this process
_SIBLING_TRIGGERS: dict[str, pd.DataFrame] = {}


class MarkSiblingTest(MarkTestStimuli):
    """Mark the events that the NeuralBench test split of ANOTHER study, its sibling,
    holds out: the same participants recorded with another device or in another study
    class, whose split the events of this study cannot reproduce.

    ``steps`` and ``trigger`` are the sibling task's, as for :class:`MarkTestStimuli`,
    but they run on the events of the sibling ``study``, loaded from ``path`` as the task
    loads it (``source``: the task's settings of the study, e.g. its ``version``) and
    cached as the pretraining studies are, as NeuralBench runs them. Participants are
    matched on their ID without the study prefix: through ``subjects`` (sibling ID -> ID
    here) if set, or as the sibling IDs that start with one of ``prefixes``, without it
    (Duan2026OmniIeeg's ``hupHUP060`` for ``HUP060``), otherwise the same IDs; compared as
    integers with ``numeric_ids`` (``01`` and ``1``). ``study_version`` follows the
    sibling's version (``source``'s, or its class's) for cache invalidation, as in
    :class:`DropSharedSubjects`.

    - A split by participant marks every event of the matched test participants (and
      validation participants with ``holdout_valid``), their recordings included.
    - A split within participants (by stimulus) marks, for each matched participant, the
      ``trigger`` events sharing ``key`` (default: the split's ``split_by``) with one of
      their test triggers there, and what :class:`MarkTestStimuli` marks around them
      (contained events, the ``window`` around each for :class:`PretrainSpans`).
    - With ``participants=False``, the sibling shows the same stimuli to other persons: a
      split within participants marks the ``trigger`` events of every participant here
      whose ``key_here`` value (default: ``key``'s column) is that of a test trigger
      there, without ``window``: these recordings are not NeuralBench's test data. With a
      split by participant, the test triggers are those of its test participants, and
      ``key`` must be set. ``stems`` compares the key values by file stem.
    """

    study: str
    path: str
    source: dict[str, tp.Any] = {}
    subjects: dict[str, str] | None = None
    prefixes: tuple[str, ...] = ()
    numeric_ids: bool = False
    key: str | None = None
    participants: bool = True
    key_here: str | None = None
    stems: bool = False
    study_version: str | None = None

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        study = ns.Study(name=self.study, path=self.path, **self.source)
        self.study_version = study.version

    def _here(self, subjects: pd.Series) -> pd.Series:
        """The IDs here (normalized, without the study prefix) of sibling participants,
        None for those not shared."""
        ids = subjects.astype(str).str.split("/", n=1).str[-1]
        if self.subjects is not None:
            ids = ids.map(lambda sid: self.subjects.get(sid))  # type: ignore[union-attr]
        elif self.prefixes:
            ids = ids.map(self._without_prefix)
        normalized = _participants(ids.fillna(""), self.numeric_ids)
        return normalized.where(ids.notna(), None)

    def _without_prefix(self, sid: str) -> str | None:
        """``sid`` without the first of ``prefixes`` it starts with, None if none."""
        prefix = next((p for p in self.prefixes if sid.startswith(p)), None)
        return None if prefix is None else sid[len(prefix) :]

    def _sibling_events(self) -> pd.DataFrame:
        """The events of the sibling study, cached in the project's cache folder."""
        from . import config_utils

        infra = {"backend": "Cached", "folder": config_utils.CACHEDIR}
        updates = copy.deepcopy(self.source)
        if updates:  # a variant of the study (e.g. a version): not the shared timelines
            updates["timelines"] = {"infra": {"folder": config_utils.CACHEDIR}}
        config = config_utils.presets().study(
            self.study, path=self.path, infra=infra, **updates
        )
        return ns.Study(**config).run()

    def sibling_triggers(self) -> pd.DataFrame:
        """The sibling's ``trigger`` events, labelled by its split steps (kept per
        process: the siblings of several studies share them)."""
        uid = self.model_dump_json(
            include={"study", "path", "source", "study_version", "steps", "trigger"}
        )
        if uid not in _SIBLING_TRIGGERS:
            events = self._sibling_events()
            labeled = events.assign(_row=np.arange(len(events)))
            for step in self.steps.values():
                labeled = step._run(labeled)  # type: ignore[attr-defined]
            triggers = labeled.loc[labeled.type == self.trigger]
            _SIBLING_TRIGGERS[uid] = triggers.drop(columns="_row").reset_index(drop=True)
        return _SIBLING_TRIGGERS[uid]

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        triggers = self.sibling_triggers()
        if not (triggers.split == "test").any():
            raise ValueError(f"No test {self.trigger} in sibling {self.study}")
        events = events.reset_index(drop=True)
        if self.column not in events.columns:
            events[self.column] = None
        by_subject = self._splits_subjects(triggers)
        if by_subject and not self.participants and self.key is None:
            msg = f"Sibling {self.study} splits by participant: other persons here share"
            raise ValueError(f"{msg} only its test stimuli, which need a key column")
        if by_subject and self.participants:
            held = ["test", "val"] if self.holdout_valid else ["test"]
            ids = set(self._here(triggers.subject[triggers.split.isin(held)]).dropna())
            here = _participants(events.subject, self.numeric_ids)
            marked = here.isin(ids).to_numpy() & (events.type != "TestWindow").to_numpy()
            events.loc[marked, self.column] = "test"
            logger.info(
                "Holding out %d participants shared with the %s split of %s",
                here[marked].nunique(),
                "/".join(held),
                self.study,
            )
            return events
        key = self.key or getattr(self.steps["split"], "split_by", None)
        if key is None or key not in triggers.columns:
            msg = f"Sibling {self.study}: a split within participants needs a key column"
            raise ValueError(f"{msg} (key={key!r})")
        test = triggers.loc[triggers.split == "test"]
        if self.participants:
            units = {
                (sid, _key_value(value, self.stems))
                for sid, value in zip(self._here(test.subject), test[key])
                if sid is not None and not pd.isna(value)
            }
        else:  # the test stimuli, whoever sees them here
            values = {_key_value(value, self.stems) for value in test[key].dropna()}
            persons = set(_participants(events.subject, self.numeric_ids))
            units = {(sid, value) for sid in persons for value in values}
        column = self.key_here or key
        if column not in events.columns:
            raise ValueError(f"Sibling {self.study}: no {column!r} column here")
        options = {name: getattr(self, name) for name in _MARK_OPTIONS}
        if not self.participants:
            options["window"] = None
        split = UnitSplit(
            column=column,
            units=tuple(sorted(units)),
            numeric_ids=self.numeric_ids,
            stems=self.stems,
        )
        logger.info(
            "Holding out %d test (participant, %s) units of %s",
            len(units),
            key,
            self.study,
        )
        return MarkTestStimuli(
            steps={"split": split}, trigger=self.trigger, **options
        )._run(events)


def _outside(start: float, stop: float, spans: np.ndarray) -> list[tuple[float, float]]:
    """The stretches of ``[start, stop]`` outside the sorted, disjoint ``spans``."""
    pieces = []
    for span_start, span_stop in spans:
        if span_stop <= start:
            continue
        if span_start >= stop:
            break
        if span_start > start:
            pieces.append((start, span_start))
        start = max(start, span_stop)
    if start < stop:
        pieces.append((start, stop))
    return pieces


class PretrainSpans(EventsTransform):
    """Add one ``PretrainSpan`` per stretch of each ``event_type`` recording outside
    the ``TestWindow`` events of its timeline, and drop the ``TestWindow`` events.

    With the segmenter's ``trigger_query`` on the spans, pretraining windows never
    overlap the held-out test windows, while the recordings, and so their extractor
    caches and preprocessing, stay whole. Recordings no longer than
    ``min_recording`` (e.g. the extractor's highpass FIR) get no span, nor do the
    stretches shorter than ``min_duration`` (a pretraining window). Spans copy the
    ``columns`` of their recording, ``split`` included when the pretraining split
    ran before; ``type_column`` (if set) receives ``event_type``.
    """

    event_type: str = "Eeg"
    min_recording: float = 0.0
    min_duration: float = 0.0
    columns: tuple[str, ...] = ("timeline", "subject", "study", "split")
    type_column: str | None = None

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        is_window = (events.type == "TestWindow").to_numpy()
        windows = {
            timeline: _union(df)
            for timeline, df in events.loc[is_window].groupby("timeline", sort=False)
        }
        events = events.loc[~is_window]
        recordings = events.loc[
            (events.type == self.event_type) & (events.duration > self.min_recording)
        ]
        columns = [c for c in self.columns if c in recordings.columns]
        empty = np.empty((0, 2))
        spans: list[dict[str, tp.Any]] = []
        records = recordings[[*columns, "start", "duration"]].to_dict("records")
        for record in tp.cast(list[dict[str, tp.Any]], records):
            stretches = _outside(
                record["start"],
                record["start"] + record["duration"],
                windows.get(record["timeline"], empty),
            )
            spans.extend(
                {
                    **record,
                    "type": "PretrainSpan",
                    "start": start,
                    "duration": stop - start,
                }
                for start, stop in stretches
                if stop - start >= self.min_duration
            )
        spans_df = pd.DataFrame(spans, columns=[*columns, "type", "start", "duration"])
        if self.type_column is not None:
            spans_df[self.type_column] = self.event_type
        logger.info(
            "%d PretrainSpan events (%.1f h) in %d of %d %s recordings, %d with "
            "test windows",
            len(spans_df),
            spans_df.duration.sum() / 3600,
            spans_df.timeline.nunique() if "timeline" in spans_df else 0,
            int((events.type == self.event_type).sum()),
            self.event_type,
            int(recordings.timeline.isin(list(windows)).sum()),
        )
        return pd.concat([events, spans_df], ignore_index=True)


class ExcludeSpans(EventsTransform):
    """Cut each ``event_type`` recording around the events of its timeline matching
    ``query``, and drop the parts inside them; a zero-duration one only cuts the
    recording.

    Unlike :class:`PretrainSpans`, each remaining part is then read and preprocessed
    on its own, so that the excluded stretches (e.g. artifacts, zero-censored data)
    skew neither its filtering nor its scaling. Matching events whose
    ``channel_field`` is set concern only those channels (e.g. one electrode's
    artifact) and cut nothing.
    """

    event_type: str
    query: str
    channel_field: str | None = None

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        spans = events.query(self.query)
        if self.channel_field is not None and self.channel_field in spans:
            spans = spans[spans[self.channel_field].isna()]
        excluded = {
            timeline: _union(df) for timeline, df in spans.groupby("timeline", sort=False)
        }
        is_cut = (events.type == self.event_type) & events.timeline.isin(list(excluded))
        pieces = []
        for row in events.loc[is_cut].itertuples(index=False):
            event = etypes.BaseSplittableEvent.from_dict(row)
            kept = _outside(
                event.start, event.start + event.duration, excluded[event.timeline]
            )
            cuts = [t - event.start for stretch in kept for t in stretch]
            for piece in event._split(cuts):
                middle = piece.start + piece.duration / 2
                if any(start < middle < stop for start, stop in kept):
                    pieces.append(piece.to_dict())
        return pd.concat([events.loc[~is_cut], pd.DataFrame(pieces)], ignore_index=True)


class EventsToWords(EventsTransform):
    """Add one Word of the ``field`` of each event matching ``query``, over its span
    (e.g. an arithmetic problem shown at once, "3 + 4 + 5", or the object to find in a
    navigation trial); with ``drop``, the events are replaced. The Words copy the
    ``columns`` of their event and take ``modality``. Their timelines then get one
    Text of all their Words from
    :class:`~neuralset.events.transforms.AddAlignedTexts` if they have no other Text."""

    query: str
    field: str = "text"
    modality: str | None = None
    drop: bool = False
    columns: tuple[str, ...] = ("timeline", "subject", "study", "language")

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        events = events.reset_index(drop=True)
        selected = events.query(self.query)
        columns = [c for c in self.columns if c in selected.columns]
        words = [
            etypes.Word.from_dict(
                dict(
                    event[columns].dropna(),
                    type="Word",
                    text=event[self.field].strip(),
                    start=event.start,
                    duration=event.duration,
                    modality=self.modality,
                )
            ).to_dict()
            for _, event in selected.iterrows()
            if isinstance(event[self.field], str) and event[self.field].strip()
        ]
        kept = events.drop(index=selected.index) if self.drop else events
        return pd.concat([kept, pd.DataFrame(words)], ignore_index=True)
