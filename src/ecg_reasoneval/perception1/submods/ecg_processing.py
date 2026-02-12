"""
Most of this code is taken from https://github.com/dieterich-lab/ecg_processing/blob/main/modules/feature_extraction.py
I have modified this code to work nicely with prominence_delineator
"""

import numpy as np
import math
import pandas as pd
import neurokit2 as nk



class ECGFeatureExtractor:
    def __init__(self, cleaned_ecg, r_peaks, waves, sampling_rate, ecg_channels):
        self.frequency = sampling_rate
        self.ecg_channels = ecg_channels
        self.cleaned_ecg = cleaned_ecg
        self.r_peaks = r_peaks
        self.waves = waves

    def extract_features(self):
        features_list = []

        for idx, ecg_sample in enumerate(self.cleaned_ecg):
            for channel_1_idx, channel in enumerate(self.ecg_channels):
                ecg_channel_1 = ecg_sample[channel_1_idx]
                r_peaks_channel_1 = self.r_peaks[idx][channel_1_idx]
                delineated_items = {}
                for key in self.waves[idx].keys():
                    delineated_items[key] = self.waves[idx][key][channel_1_idx]
    
                ecg_baseline_features = delineated_items
    
                ecg_rate = np.array(nk.ecg_rate(r_peaks_channel_1, sampling_rate=self.frequency))
                rpeak_time = self._get_time_msec(r_peaks_channel_1)
                rr_interval_avg = self._calculate_rr_interval(rpeak_time)
                pr_interval_avg, qrs_complex_avg, qt_interval_avg, st_segment_avg = self._extract_intervals(
                    delineated_items)
    
                ecg_baseline_features.update({
                    'sample_idx': idx,
                    'lead': channel,
                    'avg_heart_rate_(bpm)': np.mean(ecg_rate) if len(ecg_rate) > 0 else None,
                    'r_peaks_idxs': r_peaks_channel_1,
                    'avg_pr_interval_(msec)': pr_interval_avg,
                    'avg_qrs_complex_(msec)': qrs_complex_avg,
                    'avg_qt_interval_(msec)': qt_interval_avg,
                    'avg_rr_interval_(msec)': rr_interval_avg,
                    'avg_st_segment_(msec)': st_segment_avg,
                })
    
                for key_forvalwave in ['P', 'Q', 'R', 'S', 'T']:
                    vals = ecg_channel_1[delineated_items[f"{key_forvalwave}_deflect_idxs"]]
                    ecg_baseline_features.update({f"{key_forvalwave}_vals_(mV)": vals})
    
                features_list.append(ecg_baseline_features)


        features_df = pd.DataFrame(features_list)
        return features_df

    def _extract_intervals(self, ecg_baseline_features):
        pr_interval_avg = self._calculate_interval(
            ecg_baseline_features['P_on_idxs'], ecg_baseline_features['R_on_idxs']
        )
        qrs_complex_avg = self._calculate_interval(
            ecg_baseline_features['R_on_idxs'], ecg_baseline_features['R_off_idxs']
        )
        qt_interval_avg = self._calculate_interval(
            ecg_baseline_features['R_on_idxs'], ecg_baseline_features['T_off_idxs']
        )
        st_segment_avg = self._calculate_interval(
            ecg_baseline_features['R_off_idxs'], ecg_baseline_features['T_on_idxs']
        )
        return pr_interval_avg, qrs_complex_avg, qt_interval_avg, st_segment_avg

    def _get_time_msec(self, indices):
        # Convert sample indices to milliseconds: (index / frequency) * 1000
        return [(idx / self.frequency) * 1000 for idx in indices]

    def _calculate_interval(self, onset, offset):
        interval = []
        for a, b in zip(onset, offset):
            if math.isnan(a) or math.isnan(b):  # Check for NaN in either value
                continue
            else:
                interval.append(b - a)  # Calculate the interval

        mean_diff_samples = np.mean(interval)
        return (mean_diff_samples / self.frequency) * 1000

    @staticmethod
    def _calculate_rr_interval(rpeak_time):
        rr_intervals = np.diff(rpeak_time)
        average_rr = np.mean(rr_intervals)
        return average_rr