"""TrackEval dataset subclass for VisDrone2019-MOT with crowd ignore IoA pruning."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from eval.trackeval_shim import import_trackeval

_trackeval, MotChallenge2DBox = import_trackeval()
_TrackEvalException = _trackeval.utils.TrackEvalException
_time_decorator = _trackeval._timing.time


class VisDroneMot2DBox(MotChallenge2DBox):
    """MOTChallenge-format dataset supporting VisDrone class=13 ignore regions via IoA > 0.5."""

    def _resolve_sequence_file(self, tracker: str, seq: str, is_gt: bool) -> tuple[str, str | None]:
        if self.data_is_zipped:
            zip_file = (
                os.path.join(self.gt_fol, "data.zip")
                if is_gt
                else os.path.join(self.tracker_fol, tracker, self.tracker_sub_fol + ".zip")
            )
            return f"{seq}.txt", zip_file

        if is_gt:
            return self.config["GT_LOC_FORMAT"].format(gt_folder=self.gt_fol, seq=seq), None
        return os.path.join(self.tracker_fol, tracker, self.tracker_sub_fol, f"{seq}.txt"), None

    def _load_raw_file(self, tracker: str, seq: str, is_gt: bool) -> dict[str, Any]:
        file_path, zip_file = self._resolve_sequence_file(tracker, seq, is_gt)
        crowd_ignore_filter = {7: ["13"]} if is_gt else None
        read_data, ignore_data = self._load_simple_text_file(
            file_path,
            is_zipped=self.data_is_zipped,
            zip_file=zip_file,
            crowd_ignore_filter=crowd_ignore_filter,
        )

        num_timesteps = self.seq_lengths[seq]
        valid_time_keys = {str(t + 1) for t in range(num_timesteps)}
        extra_keys = [key for key in read_data if key not in valid_time_keys]
        if is_gt:
            extra_keys.extend(key for key in ignore_data if key not in valid_time_keys)
        if extra_keys:
            kind = "Ground-truth" if is_gt else "Tracking"
            joined = ", ".join(str(key) for key in extra_keys)
            raise _TrackEvalException(
                f"{kind} data contains invalid timesteps in seq {seq}: {joined}"
            )

        data_keys = ["ids", "classes", "dets"]
        data_keys += ["gt_crowd_ignore_regions", "gt_extras"] if is_gt else ["tracker_confidences"]
        raw_data: dict[str, Any] = {key: [None] * num_timesteps for key in data_keys}

        for t in range(num_timesteps):
            time_key = str(t + 1)
            self._populate_timestep_rows(raw_data, read_data, time_key, t, tracker, seq, is_gt)
            if is_gt:
                raw_data["gt_crowd_ignore_regions"][t] = self._parse_ignore_regions(
                    ignore_data, time_key, seq, t
                )

        key_map = (
            {"ids": "gt_ids", "classes": "gt_classes", "dets": "gt_dets"}
            if is_gt
            else {"ids": "tracker_ids", "classes": "tracker_classes", "dets": "tracker_dets"}
        )
        for src_key, dst_key in key_map.items():
            raw_data[dst_key] = raw_data.pop(src_key)
        raw_data["num_timesteps"] = num_timesteps
        raw_data["seq"] = seq
        return raw_data

    @staticmethod
    def _populate_timestep_rows(
        raw_data: dict[str, Any],
        read_data: dict[str, list[list[str]]],
        time_key: str,
        t: int,
        tracker: str,
        seq: str,
        is_gt: bool,
    ) -> None:
        if time_key not in read_data:
            raw_data["dets"][t] = np.empty((0, 4), dtype=float)
            raw_data["ids"][t] = np.empty(0, dtype=int)
            raw_data["classes"][t] = np.empty(0, dtype=int)
            if is_gt:
                raw_data["gt_extras"][t] = {"zero_marked": np.empty(0, dtype=int)}
            else:
                raw_data["tracker_confidences"][t] = np.empty(0, dtype=float)
            return

        time_data = np.asarray(read_data[time_key], dtype=float)
        min_cols = 8 if is_gt else 7
        if time_data.ndim != 2 or time_data.shape[1] < min_cols:
            raise _TrackEvalException(
                f"Cannot load {'gt' if is_gt else 'tracker'} data for {seq}: insufficient columns."
            )

        raw_data["dets"][t] = np.atleast_2d(time_data[:, 2:6])
        raw_data["ids"][t] = np.atleast_1d(time_data[:, 1]).astype(int)
        if time_data.shape[1] >= 8:
            raw_data["classes"][t] = np.atleast_1d(time_data[:, 7]).astype(int)
        elif not is_gt:
            raw_data["classes"][t] = np.ones_like(raw_data["ids"][t])
        else:
            raise _TrackEvalException(f"Missing class column in GT for {seq}, timestep {t}.")

        if is_gt:
            raw_data["gt_extras"][t] = {"zero_marked": np.atleast_1d(time_data[:, 6].astype(int))}
        else:
            raw_data["tracker_confidences"][t] = np.atleast_1d(time_data[:, 6])

    @staticmethod
    def _parse_ignore_regions(
        ignore_data: dict[str, list[list[str]]],
        time_key: str,
        seq: str,
        t: int,
    ) -> np.ndarray:
        if time_key not in ignore_data:
            return np.empty((0, 4), dtype=float)
        try:
            time_ignore = np.asarray(ignore_data[time_key], dtype=float)
            return np.atleast_2d(time_ignore[:, 2:6])
        except (ValueError, IndexError) as exc:
            raise _TrackEvalException(
                f"Cannot load crowd ignore regions for sequence {seq}, timestep {t + 1}."
            ) from exc

    def _find_tracker_removals(
        self,
        t: int,
        gt_ids: np.ndarray,
        gt_classes: np.ndarray,
        tracker_ids: np.ndarray,
        tracker_dets: np.ndarray,
        crowd_ignore_regions: np.ndarray,
        similarity_scores: np.ndarray,
        distractor_classes: list[int],
    ) -> np.ndarray:
        if not (self.do_preproc and self.benchmark != "MOT15"):
            return np.array([], dtype=int)

        to_remove_matched = np.array([], dtype=int)
        unmatched_indices = np.arange(tracker_ids.shape[0], dtype=int)

        if gt_ids.shape[0] > 0 and tracker_ids.shape[0] > 0:
            matching_scores = similarity_scores.copy()
            matching_scores[matching_scores < 0.5 - np.finfo("float").eps] = 0
            match_rows, match_cols = linear_sum_assignment(-matching_scores)
            actually_matched = matching_scores[match_rows, match_cols] > np.finfo("float").eps
            match_rows = match_rows[actually_matched]
            match_cols = match_cols[actually_matched]

            is_distractor = np.isin(gt_classes[match_rows], distractor_classes)
            to_remove_matched = match_cols[is_distractor]
            unmatched_indices = np.delete(unmatched_indices, match_cols, axis=0)

        to_remove_unmatched = np.array([], dtype=int)
        if len(unmatched_indices) > 0 and len(crowd_ignore_regions) > 0:
            unmatched_dets = tracker_dets[unmatched_indices, :]
            ioa_scores = self._calculate_box_ious(
                unmatched_dets,
                crowd_ignore_regions,
                box_format="xywh",
                do_ioa=True,
            )
            is_within_ignore = np.any(ioa_scores > 0.5 + np.finfo("float").eps, axis=1)
            to_remove_unmatched = unmatched_indices[is_within_ignore]

        return np.unique(np.concatenate((to_remove_matched, to_remove_unmatched)).astype(int))

    @staticmethod
    def _relabel_contiguous_ids(id_lists: list[np.ndarray]) -> int:
        non_empty = [arr for arr in id_lists if len(arr) > 0]
        if not non_empty:
            return 0
        unique_ids = np.unique(np.concatenate(non_empty))
        for idx, arr in enumerate(id_lists):
            if len(arr) > 0:
                id_lists[idx] = np.searchsorted(unique_ids, arr).astype(int, copy=False)
        return len(unique_ids)

    @_time_decorator
    def get_preprocessed_seq_data(self, raw_data: dict[str, Any], cls: str) -> dict[str, Any]:
        self._check_unique_ids(raw_data)
        if cls not in self.valid_classes:
            raise _TrackEvalException(f"Class '{cls}' is not evaluatable for {self.get_name()}.")

        distractor_class_names = [
            "person_on_vehicle",
            "static_person",
            "distractor",
            "reflection",
        ]
        distractor_classes = [self.class_name_to_class_id[name] for name in distractor_class_names]
        cls_id = self.class_name_to_class_id[cls]

        data_keys = [
            "gt_ids",
            "tracker_ids",
            "gt_dets",
            "tracker_dets",
            "tracker_confidences",
            "similarity_scores",
        ]
        num_timesteps = raw_data["num_timesteps"]
        data: dict[str, Any] = {key: [None] * num_timesteps for key in data_keys}
        num_gt_dets = 0
        num_tracker_dets = 0

        for t in range(num_timesteps):
            gt_ids = raw_data["gt_ids"][t]
            gt_dets = raw_data["gt_dets"][t]
            gt_classes = raw_data["gt_classes"][t]
            gt_zero_marked = raw_data["gt_extras"][t]["zero_marked"]
            crowd_ignore_regions = raw_data["gt_crowd_ignore_regions"][t]

            tracker_ids = raw_data["tracker_ids"][t]
            tracker_dets = raw_data["tracker_dets"][t]
            tracker_classes = raw_data["tracker_classes"][t]
            tracker_confidences = raw_data["tracker_confidences"][t]
            similarity_scores = raw_data["similarity_scores"][t]

            if len(tracker_classes) > 0 and np.max(tracker_classes) > 1:
                raise _TrackEvalException(
                    f"Non pedestrian class ({int(np.max(tracker_classes))}) in {raw_data['seq']}."
                )

            to_remove_tracker = self._find_tracker_removals(
                t=t,
                gt_ids=gt_ids,
                gt_classes=gt_classes,
                tracker_ids=tracker_ids,
                tracker_dets=tracker_dets,
                crowd_ignore_regions=crowd_ignore_regions,
                similarity_scores=similarity_scores,
                distractor_classes=distractor_classes,
            )

            data["tracker_ids"][t] = np.delete(tracker_ids, to_remove_tracker, axis=0)
            data["tracker_dets"][t] = np.delete(tracker_dets, to_remove_tracker, axis=0)
            data["tracker_confidences"][t] = np.delete(
                tracker_confidences, to_remove_tracker, axis=0
            )
            similarity_scores = np.delete(similarity_scores, to_remove_tracker, axis=1)

            if self.do_preproc and self.benchmark != "MOT15":
                gt_to_keep = np.not_equal(gt_zero_marked, 0) & np.equal(gt_classes, cls_id)
            else:
                gt_to_keep = np.not_equal(gt_zero_marked, 0)
            data["gt_ids"][t] = gt_ids[gt_to_keep]
            data["gt_dets"][t] = gt_dets[gt_to_keep, :]
            data["similarity_scores"][t] = similarity_scores[gt_to_keep]

            num_tracker_dets += len(data["tracker_ids"][t])
            num_gt_dets += len(data["gt_ids"][t])

        data["num_gt_ids"] = self._relabel_contiguous_ids(data["gt_ids"])
        data["num_tracker_ids"] = self._relabel_contiguous_ids(data["tracker_ids"])
        data["num_tracker_dets"] = num_tracker_dets
        data["num_gt_dets"] = num_gt_dets
        data["num_timesteps"] = num_timesteps
        data["seq"] = raw_data["seq"]

        self._check_unique_ids(data, after_preproc=True)
        return data
