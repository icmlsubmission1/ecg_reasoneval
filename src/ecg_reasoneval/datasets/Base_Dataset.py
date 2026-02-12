from abc import ABC, abstractmethod
from typing import Dict, Any
import re

from ecg_reasoneval.paths_config import PTBXL_RECORDS


class Base_Dataset(ABC):
    """
    Abstract Base Dataset that enforces return keys for ecg_reasoningtrace and ecg_signal.
    """
    def __init__(self):
        super().__init__()

    @abstractmethod
    def __len__(self):
        """Child classes must implement this to return dataset length."""
        pass

    def force_updatelen(self, num):
        self.__class__.__len__ = lambda self: num
    
    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __getitem__(self, idx):
        """
        The public interface. Do NOT override this in child classes.
        This method calls the child's logic and validates the output.
        """
        # 1. Call the child's implementation
        sample = self._get_sample(idx)

        # 2. Enforce structure
        required_keys = [
                         'ecg_reasoningtrace', 
                         'ecg_signal',
                         ]
        
        if not isinstance(sample, dict):
            raise TypeError(f"{self.__class__.__name__}._get_sample must return a dict, got {type(sample)}.")

        for key in required_keys:
            if key not in sample:
                raise KeyError(
                    f"Invalid Dataset Implementation: {self.__class__.__name__} "
                    f"must return key '{key}' in its _get_sample method."
                )

        return sample

    @abstractmethod
    def _get_sample(self, idx) -> Dict[str, Any]:
        """
        Abstract method where child classes implement their loading logic.
        MUST return a dictionary containing 'ecg_reasoningtrace' and 'ecg_signal'.
        """

    def build_ecg_path(self, ecg_id: int) -> str:
        ecg_id_int = int(ecg_id)
        folder_name = f"{(ecg_id_int // 1000) * 1000:05d}"
        filename = f"{ecg_id_int:05d}_hr"
        return str(PTBXL_RECORDS / folder_name / filename)

    def censor_diagnosis(self, text, target_phrase="left anterior fascicular block", replacement = "[censored]"):
        # regex pattern: escapes special characters and flags for case-insensitivity
        pattern = re.compile(re.escape(target_phrase), re.IGNORECASE)
        
        return pattern.sub(replacement, text)

    def flip_antonyms(self, text: str) -> str:
        if not isinstance(text, str) or not text:
            return text

        swap_pairs = [
            (["wide"], ["narrow"]),
            (["elevation"], ["depression"]),
            (["regular"], ["irregular"]),
            (["upright"], ["inverted"]),
            (["prolonged"], ["shortened"]),
            (["left"], ["right"]),
            (["high"], ["low"]),
            (["poor"], ["normal"]),
            (["absent", "flat"], ["present", "peak"]),
            (["fusion", "fused"], ["distinct", "capture"]),
        ]

        rhythm_cycle = [
            "sinus rhythm",
            "sinus bradycardia",
            "sinus tachycardia",
            "atrial fibrillation",
            "atrial flutter",
            "junctional rhythm",
        ]

        mapping = {}
        for left_set, right_set in swap_pairs:
            for left_term, right_term in zip(left_set, right_set):
                mapping[left_term] = right_term
                mapping[right_term] = left_term

            if len(left_set) != len(right_set):
                for term in left_set[len(right_set):]:
                    mapping[term] = right_set[0]
                for term in right_set[len(left_set):]:
                    mapping[term] = left_set[0]

        for idx, term in enumerate(rhythm_cycle):
            mapping[term] = rhythm_cycle[(idx + 1) % len(rhythm_cycle)]

        normalized_mapping = {key.lower(): value for key, value in mapping.items()}
        terms = sorted(normalized_mapping.keys(), key=len, reverse=True)
        pattern = re.compile(r"\b(" + "|".join(map(re.escape, terms)) + r")\b", re.IGNORECASE)

        def preserve_case(original: str, replacement: str) -> str:
            if original.isupper():
                return replacement.upper()
            if original.islower():
                return replacement.lower()
            if original.istitle():
                return replacement.title()
            return replacement

        def replacer(match: re.Match) -> str:
            matched = match.group(0)
            replacement = normalized_mapping.get(matched.lower(), matched)
            return preserve_case(matched, replacement)

        return pattern.sub(replacer, text)
