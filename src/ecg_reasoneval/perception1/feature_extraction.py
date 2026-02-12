"""
Feature Extraction Code
"""

import numpy as np
import pandas as pd
import neurokit2 as nk
from ecg_reasoneval.perception1.submods.prominence_delineator import ProminenceDelineator 
from ecg_reasoneval.perception1.submods.ecg_processing import ECGFeatureExtractor 
from ecg_reasoneval.utils.utils import PrintLog
import time

def clean_full_signal(signal, fs=500):
    """
    Fills NaNs and cleans each lead of a multi-channel ECG signal.
    Input shape: (channels, samples) e.g., (12, 5000)
    Output shape: (channels, samples)
    """
    def process_lead(lead):
        # 1. Forward fill then Backward fill using Pandas (most robust)
        # We handle NaNs before passing to NeuroKit
        filled_lead = pd.Series(lead).ffill().bfill().to_numpy()

        # 2. Check if lead is all NaNs (ffill/bfill won't help if no data exists)
        if np.isnan(filled_lead).all():
            return filled_lead

        # 3. Apply NeuroKit cleaning
        return nk.ecg_clean(filled_lead, sampling_rate=fs)

    # Apply process_lead to each lead (axis=1 because signal is 12x5000)
    cleaned_signal = np.apply_along_axis(process_lead, axis=1, arr=signal)

    return cleaned_signal

def feature_extract(ecg_signal, 
                    ecg_channels = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6'], 
                    sampling_frequency=500,
                    tolerance=25,
                    verbose=1,
                    print_logger: PrintLog = PrintLog()
                    ):
    """
    Returns delineated features 
    args:
        ecg_signal (np.array) of shape (C, T) where C is # leads and T is time.
        sampling_frequency (int)
    returns:
        ecg_cleaned (np.array) of shape (C, T) 
        ecg_features_dict (Dict[str, Dict]) keyed by lead name with scalar and array values

    """
    start_time = time.time()
    PromDelineator = ProminenceDelineator(sampling_frequency=sampling_frequency)

    ecg_cleaned = PromDelineator.clean_ecg(ecg_signal)
    rpeaks = PromDelineator.find_rpeaks(ecg_cleaned)
    rpeaks_synced = synchronize_rpeaks(rpeaks, tolerance=25, min_votes=6)
    # rpeaks_synced = consolidate_r_peaks(rpeaks, tolerance=25, min_votes=6)
    waves = PromDelineator.find_waves_multilead(ecg_cleaned, rpeaks_multilead=rpeaks_synced)
    waves = {
        (f"{k}_deflect" if len(k) == 1 else k): v 
        for k, v in waves.items()
    }
    waves = {f"{key}_idxs": value for key, value in waves.items()}

    feature_extractor = ECGFeatureExtractor([ecg_cleaned], 
                                            [rpeaks_synced], 
                                            [waves], 
                                            sampling_frequency, 
                                            ecg_channels=ecg_channels)
    ecg_features_df = feature_extractor.extract_features()
    ecg_features_dict = _build_ecg_features_dict(
        ecg_features_df,
        ecg_cleaned,
        sampling_frequency=sampling_frequency,
        ecg_channels=ecg_channels,
    )

    print_logger.printlog(f"FeatExtract Duration: {time.time() - start_time:.2f} seconds", print=verbose > 0)

    return np.array(ecg_cleaned), ecg_features_dict

def _to_float(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple, np.ndarray)):
        if len(value) == 0:
            return None
        return float(np.nanmean(value))
    if isinstance(value, (np.floating, float, int)):
        if isinstance(value, float) and np.isnan(value):
            return None
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

def _to_array(value, dtype):
    if value is None:
        return np.array([], dtype=dtype)
    if isinstance(value, np.ndarray):
        return value.astype(dtype, copy=False) if dtype is not None else value
    if isinstance(value, (list, tuple)):
        return np.array(value, dtype=dtype)
    if isinstance(value, (np.floating, float, int)):
        if isinstance(value, float) and np.isnan(value):
            return np.array([], dtype=dtype)
        return np.array([value], dtype=dtype)
    return np.array([], dtype=dtype)

def _clean_index_array(value):
    arr = _to_array(value, dtype=float)
    if arr.size == 0:
        return np.array([], dtype=int)
    arr = arr[np.isfinite(arr)]
    return arr.astype(int)

def _calculate_st_deviation(ecg_lead, p_off_idxs, r_on_idxs, r_off_idxs, sampling_frequency, st_offset_msec=60):
    if ecg_lead is None:
        return None
    if len(p_off_idxs) == 0 or len(r_on_idxs) == 0 or len(r_off_idxs) == 0:
        return None

    st_offset_samples = int(round((st_offset_msec / 1000.0) * sampling_frequency))
    deviations = []
    max_len = min(len(p_off_idxs), len(r_on_idxs), len(r_off_idxs))
    for i in range(max_len):
        p_off = p_off_idxs[i]
        r_on = r_on_idxs[i]
        r_off = r_off_idxs[i]
        if r_on <= p_off:
            continue
        baseline_segment = ecg_lead[p_off:r_on]
        if baseline_segment.size == 0:
            continue
        st_idx = r_off + st_offset_samples
        if st_idx < 0 or st_idx >= len(ecg_lead):
            continue
        baseline = float(np.mean(baseline_segment))
        deviations.append(float(ecg_lead[st_idx] - baseline))

    if len(deviations) == 0:
        return None
    return float(np.mean(deviations))

def _empty_feature_entry():
    return {
        "avg_PR_interval_(msec)": None,
        "avg_QRS_interval_(msec)": None,
        "avg_QT_interval_(msec)": None,
        "avg_QTc_interval_(msec)": None,
        "avg_RR_interval_(msec)": None,
        "avg_heart_rate_(bpm)": None,
        "avg_ST_segment_(msec)": None,
        "avg_P_peak_amp_(mv)": None,
        "avg_QRS_peak_amp_(mv)": None,
        "avg_T_peak_amp_(mv)": None,
        "avg_ST_deviation_(mv)": None,
        "RR_intervals_(msec)": np.array([], dtype=float),
        "P_on_idxs": np.array([], dtype=int),
        "P_off_idxs": np.array([], dtype=int),
        "QRS_on_idxs": np.array([], dtype=int),
        "QRS_off_idxs": np.array([], dtype=int),
        "T_on_idxs": np.array([], dtype=int),
        "T_off_idxs": np.array([], dtype=int),
    }

def _build_ecg_features_dict(ecg_features_df, ecg_cleaned, sampling_frequency, ecg_channels):
    features_dict = {}

    if ecg_features_df is None or len(ecg_features_df) == 0:
        for lead in ecg_channels:
            features_dict[lead] = _empty_feature_entry()
        return features_dict

    for lead in ecg_channels:
        lead_rows = ecg_features_df[ecg_features_df["lead"] == lead]
        if lead_rows.empty:
            features_dict[lead] = _empty_feature_entry()
            continue

        row = lead_rows.iloc[0]
        lead_idx = ecg_channels.index(lead)
        ecg_lead = ecg_cleaned[lead_idx] if ecg_cleaned is not None else None

        p_vals = _to_array(row.get("P_vals_(mV)"), dtype=float)
        r_vals = _to_array(row.get("R_vals_(mV)"), dtype=float)
        t_vals = _to_array(row.get("T_vals_(mV)"), dtype=float)
        r_peaks = _clean_index_array(row.get("r_peaks_idxs"))

        rr_intervals = np.diff(r_peaks) if r_peaks.size > 1 else np.array([], dtype=float)
        rr_intervals_msec = (rr_intervals / sampling_frequency) * 1000.0

        avg_qt = _to_float(row.get("avg_qt_interval_(msec)"))
        avg_rr = _to_float(row.get("avg_rr_interval_(msec)"))
        avg_qtc = None
        if avg_qt is not None and avg_rr is not None and avg_rr > 0:
            avg_qtc = float(avg_qt / np.sqrt(avg_rr / 1000.0))

        p_on_idxs = _clean_index_array(row.get("P_on_idxs"))
        p_off_idxs = _clean_index_array(row.get("P_off_idxs"))
        r_on_idxs = _clean_index_array(row.get("R_on_idxs"))
        r_off_idxs = _clean_index_array(row.get("R_off_idxs"))
        t_on_idxs = _clean_index_array(row.get("T_on_idxs"))
        t_off_idxs = _clean_index_array(row.get("T_off_idxs"))

        avg_st_deviation = _calculate_st_deviation(
            ecg_lead,
            p_off_idxs=p_off_idxs,
            r_on_idxs=r_on_idxs,
            r_off_idxs=r_off_idxs,
            sampling_frequency=sampling_frequency,
        )

        features_dict[lead] = {
            "avg_PR_interval_(msec)": _to_float(row.get("avg_pr_interval_(msec)")),
            "avg_QRS_interval_(msec)": _to_float(row.get("avg_qrs_complex_(msec)")),
            "avg_QT_interval_(msec)": avg_qt,
            "avg_QTc_interval_(msec)": avg_qtc,
            "avg_RR_interval_(msec)": avg_rr,
            "avg_heart_rate_(bpm)": _to_float(row.get("avg_heart_rate_(bpm)")),
            "avg_ST_segment_(msec)": _to_float(row.get("avg_st_segment_(msec)")),
            "avg_P_peak_amp_(mv)": _to_float(p_vals),
            "avg_QRS_peak_amp_(mv)": _to_float(r_vals),
            "avg_T_peak_amp_(mv)": _to_float(t_vals),
            "avg_ST_deviation_(mv)": avg_st_deviation,
            "RR_intervals_(msec)": rr_intervals_msec.astype(float, copy=False),
            "P_on_idxs": p_on_idxs,
            "P_off_idxs": p_off_idxs,
            "QRS_on_idxs": r_on_idxs,
            "QRS_off_idxs": r_off_idxs,
            "T_on_idxs": t_on_idxs,
            "T_off_idxs": t_off_idxs,
        }

    return features_dict

def _process_cluster(cluster, min_votes):
    unique_leads = set(p[1] for p in cluster)
    if len(unique_leads) >= min_votes:
        return int(np.median([p[0] for p in cluster]))
    return None

def consolidate_r_peaks(r_peaks_list, tolerance=25, min_votes=6):
    all_peaks = []
    
    for lead_idx, lead_peaks in enumerate(r_peaks_list):
        # Ensure lead_peaks is a flat 1D array/list
        # If lead_peaks contains arrays, this flattening helps
        flat_peaks = np.atleast_1d(lead_peaks).flatten()
        
        for p in flat_peaks:
            # We cast to float/int to ensure we are storing a scalar, 
            # not a 0-d or 1-d numpy array object
            all_peaks.append((float(p), lead_idx))
            
    # Now sorting will work because it's comparing numbers, not arrays
    all_peaks.sort(key=lambda x: x[0])
    
    if not all_peaks:
        return np.array([])

    consolidated_peaks = []
    current_cluster = [all_peaks[0]]

    for i in range(1, len(all_peaks)):
        peak_val, lead_id = all_peaks[i]
        cluster_center = np.mean([p[0] for p in current_cluster])
        
        if peak_val - cluster_center <= tolerance:
            current_cluster.append(all_peaks[i])
        else:
            final_peak = _process_cluster(current_cluster, min_votes)
            if final_peak is not None:
                consolidated_peaks.append(final_peak)
            current_cluster = [all_peaks[i]]
            
    # Final cluster check
    final_peak = _process_cluster(current_cluster, min_votes)
    if final_peak is not None:
        consolidated_peaks.append(final_peak)

    return [np.array(consolidated_peaks) for i in range(len(r_peaks_list))]


def synchronize_rpeaks(r_peaks_list, tolerance=25, min_votes=9):
    """
    Consolidates peaks but preserves original timing for each lead.
    Missing peaks in a lead are filled with the consensus median.
    """
    all_peaks = []
    for lead_idx, lead_peaks in enumerate(r_peaks_list):
        flat_peaks = np.atleast_1d(lead_peaks).flatten()
        for p in flat_peaks:
            all_peaks.append({'val': float(p), 'lead': lead_idx})
            
    # Sort all peaks by their sample position
    all_peaks.sort(key=lambda x: x['val'])
    
    if not all_peaks:
        return [np.array([]) for _ in range(12)]

    clusters = []
    if all_peaks:
        current_cluster = [all_peaks[0]]
        
        for i in range(1, len(all_peaks)):
            # Compare current peak to the average of the cluster
            cluster_avg = np.mean([p['val'] for p in current_cluster])
            if all_peaks[i]['val'] - cluster_avg <= tolerance:
                current_cluster.append(all_peaks[i])
            else:
                clusters.append(current_cluster)
                current_cluster = [all_peaks[i]]
        clusters.append(current_cluster)

    # Prepare 12 lists (one for each lead)
    synchronized_leads = [[] for _ in range(12)]

    for cluster in clusters:
        # Check how many unique leads are in this cluster
        leads_in_cluster = {p['lead']: p['val'] for p in cluster}
        
        if len(leads_in_cluster) >= min_votes:
            # Calculate the consensus (median) for missing leads
            cluster_median = int(np.median([p['val'] for p in cluster]))
            
            for lead_idx in range(12):
                if lead_idx in leads_in_cluster:
                    # Use the lead's original peak (handles multiple peaks in one lead by taking the first)
                    # Note: usually a cluster should only have 1 peak per lead
                    synchronized_leads[lead_idx].append(int(leads_in_cluster[lead_idx]))
                else:
                    # Fill the gap with the median
                    synchronized_leads[lead_idx].append(cluster_median)

    # Convert back to numpy arrays
    return [np.array(lead) for lead in synchronized_leads]
    

