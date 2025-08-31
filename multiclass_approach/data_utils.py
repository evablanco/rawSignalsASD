import pandas as pd
from torch.utils.data import Dataset
import torch
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
import seaborn as sns
from collections import defaultdict
from scipy.signal import butter, filtfilt


CALM, PRE_ATTACK, ATTACK = 0, 1, 2


def load_data_to_dict(path, selected_columns=None):
    df = pd.read_csv(path, dtype={'SubjectID': str, 'SessionID': str})
    if selected_columns is None:  # default features: all, labels: combined
        selected_columns = ['EDA', 'ACC_X', 'ACC_Y', 'ACC_Z', 'BVP']
    base_columns = ['Timestamp', 'SubjectID', 'SessionID', 'Condition']
    all_columns = base_columns + selected_columns
    final_columns = selected_columns + ['Condition']
    df = df[all_columns]
    data_dict = {}
    for (subject_id, session_id), group_df in df.groupby(['SubjectID', 'SessionID']):
        group_df['Timestamp'] = pd.to_datetime(group_df['Timestamp'], unit='ms')
        group_df = group_df.set_index('Timestamp')
        if subject_id not in data_dict:
            data_dict[subject_id] = {}
        data_dict[subject_id][session_id] = group_df[final_columns]
    return data_dict


def analyze_extremes_distribution_prev(data_dict, output_dir='./'):
    feature_extremes = defaultdict(list)
    # Iterate through each subject and session
    for subject_data in data_dict.values():
        for session_df in subject_data.values():
            for feature in session_df.columns[:-1]:  # exclude 'Condition'
                feature_series = session_df[feature]
                feature_extremes[feature].extend(feature_series.tolist())
    # Plot histograms for each feature
    plt.figure(figsize=(20, 10))
    for i, (feature, values) in enumerate(feature_extremes.items(), 1):
        plt.subplot(2, 3, i)
        sns.histplot(values, bins=100, kde=True)
        plt.title(f'Distribution of {feature}')
        plt.xlabel('Value')
        plt.ylabel('Frequency')
    plt.tight_layout()
    save_path = output_dir + 'feature_values_distribution.png'
    plt.savefig(save_path)
    #plt.show()
    print('Distribution saved in ', save_path, '.')
    return feature_extremes


def analyze_extremes_distribution(
    data_dict,
    output_dir='./',
    means=None,
    stds=None,
    selected_columns=None  # e.g., ['EDA', 'ACC_X', 'ACC_Y', 'ACC_Z', 'BVP']
):
    feature_extremes = defaultdict(list)

    # Build mapping from feature name to mean/std if provided
    if means is not None and stds is not None and selected_columns is not None:
        mean_dict = {feat: mu for feat, mu in zip(selected_columns, means)}
        std_dict = {feat: sigma for feat, sigma in zip(selected_columns, stds)}
    else:
        mean_dict = {}
        std_dict = {}

    # Iterate through each subject and session
    for subject_data in data_dict.values():
        for session_df in subject_data.values():
            for feature in session_df.columns[:-1]:  # exclude 'Condition'
                feature_series = session_df[feature]

                # Apply normalization if possible
                if feature in mean_dict and feature in std_dict:
                    mu = mean_dict[feature]
                    sigma = std_dict[feature]
                    if sigma != 0:
                        feature_series = (feature_series - mu) / sigma
                    else:
                        print(f"Warning: std is 0 for feature {feature}. Skipping normalization.")

                feature_extremes[feature].extend(feature_series.tolist())

    # Plot histograms
    plt.figure(figsize=(20, 10))
    for i, (feature, values) in enumerate(feature_extremes.items(), 1):
        plt.subplot(2, 3, i)
        sns.histplot(values, bins=100, kde=True)
        plt.title(f'Distribution of {feature}')
        plt.xlabel('Value')
        plt.ylabel('Frequency')

    plt.tight_layout()
    save_path = output_dir + 'feature_value_distribution.png'
    plt.savefig(save_path)
    print('Distribution saved in:', save_path)
    return feature_extremes


def count_out_of_range_values(data_dict, acc_limit_g=8.0, eda_range=(0.01, 100), bvp_limit=3000, output_dir='./'):
    """
    Counts how many values are outside the valid physical ranges for each sensor.

    Parameters:
    - data_dict: data dictionary {subject: {session: DataFrame}}
    - acc_limit_g: limit in g for the accelerometer (default ±8g)
    - eda_range: tuple with valid range for EDA (default 0.01–100 µS)
    - bvp_limit: absolute limit for BVP (default ±3000)

    Returns:
    - dictionary with the percentages of values outside the range per sensor.
    """
    acc_limit = acc_limit_g * 9.81  # convertir a m/s^2
    stats = defaultdict(lambda: {'total': 0, 'outliers': 0})

    for subject_data in data_dict.values():
        for session_df in subject_data.values():
            for feature in ['ACC_X', 'ACC_Y', 'ACC_Z']:
                values = session_df[feature].values
                stats[feature]['total'] += len(values)
                stats[feature]['outliers'] += np.sum((values < -acc_limit) | (values > acc_limit))
            eda_vals = session_df['EDA'].values
            stats['EDA']['total'] += len(eda_vals)
            stats['EDA']['outliers'] += np.sum((eda_vals < eda_range[0]) | (eda_vals > eda_range[1]))
            bvp_vals = session_df['BVP'].values
            stats['BVP']['total'] += len(bvp_vals)
            stats['BVP']['outliers'] += np.sum(np.abs(bvp_vals) > bvp_limit)

    labels = []
    percentages = []
    for sensor, d in stats.items():
        percent = 100 * d['outliers'] / d['total'] if d['total'] > 0 else 0
        labels.append(sensor)
        percentages.append(percent)

    plt.figure(figsize=(8, 5))
    plt.bar(labels, percentages, color='tomato')
    plt.ylabel('% values outside range')
    plt.title('Proportion of values outside physical limits per sensor')
    plt.ylim(0, max(5, max(percentages) + 1))
    for i, val in enumerate(percentages):
        plt.text(i, val + 0.3, f"{val:.2f}%", ha='center')
    plt.tight_layout()
    plt.savefig(output_dir+'outliers_distribution.png')
    #plt.show()
    return dict(stats)


def analyze_acc_out_of_range_raw(data_dict, acc_columns=['ACC_X', 'ACC_Y', 'ACC_Z']):
    # Define the thresholds in m/s² for ±2g, ±4g, ±8g
    g = 9.81
    thresholds = {
        '2g': 2 * g,
        '4g': 4 * g,
        '8g': 8 * g
    }
    total_counts = defaultdict(int)
    out_of_range_counts = {key: defaultdict(int) for key in thresholds}
    for subject_sessions in data_dict.values():
        for df in subject_sessions.values():
            for axis in acc_columns:
                values = df[axis].values
                total_counts[axis] += len(values)
                for key, threshold in thresholds.items():
                    outliers = np.logical_or(values > threshold, values < -threshold)
                    out_of_range_counts[key][axis] += np.sum(outliers)

    results = []
    for key in thresholds:
        for axis in acc_columns:
            total = total_counts[axis]
            outliers = out_of_range_counts[key][axis]
            percentage = 100 * outliers / total
            results.append({
                'Threshold': key,
                'Axis': axis,
                'Outliers': outliers,
                'Total': total,
                'Percentage': round(percentage, 4)
            })

    result_df = pd.DataFrame(results)
    return result_df


def analyze_likely_acc_sensor_range_from_raw(data_dict, acc_columns=['ACC_X', 'ACC_Y', 'ACC_Z']):
    """
    Analiza qué configuración de rango del sensor de acelerómetro (±2g, ±4g, ±8g) es más probable
    suponiendo que los valores del dataset están en formato digital sin transformar [-128, 127].
    """
    g = 9.81  # gravedad
    candidate_ranges_g = [2, 4, 8]
    results = []

    for sensor_range_g in candidate_ranges_g:
        full_scale = sensor_range_g * g
        scale_factor = (2 * full_scale) / 255

        total_counts = defaultdict(int)
        outlier_counts = defaultdict(int)

        for subject_sessions in data_dict.values():
            for df in subject_sessions.values():
                for axis in acc_columns:
                    raw_values = df[axis].values
                    physical_values = raw_values * scale_factor

                    total_counts[axis] += len(physical_values)
                    outliers = np.logical_or(physical_values > full_scale, physical_values < -full_scale)
                    outlier_counts[axis] += np.sum(outliers)

        for axis in acc_columns:
            total = total_counts[axis]
            outliers = outlier_counts[axis]
            percentage = 100 * outliers / total
            results.append({
                'Assumed_Sensor_Range_g': sensor_range_g,
                'Axis': axis,
                'Outliers': int(outliers),
                'Total': int(total),
                'Percentage': round(percentage, 4)
            })

    result_df = pd.DataFrame(results)
    return result_df


def analyze_likely_acc_sensor_range_full(data_dict, acc_columns=['ACC_X', 'ACC_Y', 'ACC_Z']):
    g = 9.81
    assumed_ranges_g = [2, 4, 8]
    thresholds_g = [2, 4, 8]
    results = []
    for assumed_range in assumed_ranges_g:
        #scale_factor = (2 * assumed_range * g) / 255
        total_counts = defaultdict(int)
        outlier_counts_by_thresh = {thresh: defaultdict(int) for thresh in thresholds_g}

        for subject_sessions in data_dict.values():
            for df in subject_sessions.values():
                for axis in acc_columns:
                    physical_values = df[axis].values #* scale_factor
                    total_counts[axis] += len(physical_values)
                    for thresh in thresholds_g:
                        limit = thresh * g
                        outliers = np.logical_or(physical_values > limit, physical_values < -limit)
                        outlier_counts_by_thresh[thresh][axis] += np.sum(outliers)
        for thresh in thresholds_g:
            for axis in acc_columns:
                total = total_counts[axis]
                outliers = outlier_counts_by_thresh[thresh][axis]
                percentage = 100 * outliers / total
                results.append({
                    'Assumed_Sensor_Range_g': assumed_range,
                    'Outlier_Threshold_g': thresh,
                    'Axis': axis,
                    'Outliers': outliers,
                    'Total': total,
                    'Percentage': round(percentage, 4)
                })

    return pd.DataFrame(results)


def plot_acc_histograms(data_dict, acc_columns=['ACC_X', 'ACC_Y', 'ACC_Z'], sensor_range_g=4, bins=100):
    g = 9.81
    #scale_factor = (2 * sensor_range_g * g) / 255  # Convert digital to physical
    acc_data = defaultdict(list)
    for user_sessions in data_dict.values():
        for df in user_sessions.values():
            for axis in acc_columns:
                if axis in df.columns:
                    acc_data[axis].extend(df[axis].values)
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    for i, axis in enumerate(acc_columns):
        raw_values = np.array(acc_data[axis])
        physical_values = raw_values #* scale_factor
        axs[i].hist(physical_values, bins=bins, color='skyblue', edgecolor='black')
        axs[i].set_title(f'{axis} (converted to m/s²)')
        axs[i].set_xlabel('Acceleration (m/s²)')
        axs[i].set_ylabel('Frequency')
        axs[i].axvline(sensor_range_g * g, color='red', linestyle='--', label=f'+{sensor_range_g}g')
        axs[i].axvline(-sensor_range_g * g, color='red', linestyle='--', label=f'-{sensor_range_g}g')
        axs[i].legend()

    plt.suptitle(f'Distribution of Accelerometer Values (Assumed Sensor Range: ±{sensor_range_g}g)', fontsize=14)
    plt.tight_layout()
    plt.savefig('./acc_values_g'+ str(sensor_range_g) + '.png')
    plt.show()



# win_size = freq default
def apply_rolling_average(data_dict, selected_columns=None, window_size=5):
    print('Dealing with outliers... rolling avg. (win_size=', window_size, ')')
    if selected_columns is None:
        selected_columns = ['EDA', 'ACC_X', 'ACC_Y', 'ACC_Z', 'BVP']
    new_data_dict = {}
    for subject_id in data_dict:
        new_data_dict[subject_id] = {}
        for session_id, df in data_dict[subject_id].items():
            smoothed_df = df.copy()
            for col in selected_columns:
                smoothed_df[col] = smoothed_df[col].rolling(window=window_size, min_periods=1, center=True).mean()
            new_data_dict[subject_id][session_id] = smoothed_df
    return new_data_dict


def apply_clipping(data_dict, clip_type='zscore', threshold=3, percs=(1, 99), fixed_bounds=None, selected_columns=None):
    """
    Apply clipping (floor & ceiling) to biosignal data per session and feature.

    Parameters:
    - data_dict: nested dict[subject][session] -> DataFrame
    - clip_type: 'zscore', 'percentile', or 'fixed'
    - threshold: z-score threshold if using 'zscore'
    - percs: tuple of lower and upper percentiles for 'percentile' method
    - fixed_bounds: dict with feature: (min, max) if using 'fixed'
    - selected_columns: list of feature names to apply clipping to

    Returns:
    - clipped_data_dict: same structure with clipped values

    Usage:
    - clipped = apply_clipping(data_dict, clip_type='zscore', threshold=3)
    - clipped = apply_clipping(data_dict, clip_type='percentile', percs=(1, 99))
    - clipped = apply_clipping(data_dict, clip_type='fixed', fixed_bounds=bounds) (bounds = {'BVP': (-3000, 3000), 'EDA': (0, 50)})
    fixed_bounds = {
        'EDA': (0.01, 100),
        'BVP': (-1000, 1000),   # conservador
        'ACC_X': (-78.5, 78.5),
        'ACC_Y': (-78.5, 78.5),
        'ACC_Z': (-78.5, 78.5),
    }
    from:
    ALTALEB, A. (2022). Machine Learning and Deep Learning approaches for stress detection using Empatica E4 bracelet.

    """
    print('Dealing with outliers... ', clip_type)
    clipped_data_dict = {}
    for subject_id in data_dict:
        clipped_data_dict[subject_id] = {}
        for session_id, df in data_dict[subject_id].items():
            clipped_df = df.copy()
            for col in selected_columns or df.columns.drop('Condition'):
                values = clipped_df[col].values
                if clip_type == 'zscore':
                    mean, std = values.mean(), values.std() + 1e-8
                    lower, upper = mean - threshold * std, mean + threshold * std
                elif clip_type == 'percentile':
                    lower, upper = np.percentile(values, percs)
                elif clip_type == 'fixed':
                    lower, upper = fixed_bounds.get(col, (-np.inf, np.inf))
                else:
                    raise ValueError("clip_type must be 'zscore', 'percentile', or 'fixed'")
                clipped_df[col] = np.clip(values, lower, upper)
            clipped_data_dict[subject_id][session_id] = clipped_df
    return clipped_data_dict


def preprocess_out_of_range_with_rolling(data_dict, window_size=64, sensor_range_g_th=4):
    """
    Preprocess sensor data with:
    1. Conversion of raw ACC values to m/s² based on assumed sensor range.
    2. Clipping out-of-range values using physical limits.
    3. Rolling average smoothing only applied to outlier positions.
    """
    g = 9.81
    #scale_factor = (2 * sensor_range_g * g) / 255  # Conversion from raw to m/s²
    sensor_ranges = {
        'EDA': (0.01, 100),
        'ACC_X': (-sensor_range_g_th * g, sensor_range_g_th * g),
        'ACC_Y': (-sensor_range_g_th * g, sensor_range_g_th * g),
        'ACC_Z': (-sensor_range_g_th * g, sensor_range_g_th * g),
        'BVP': (0, 1000)
    }
    print(f"Preprocessing with ±{sensor_range_g_th}g ({sensor_range_g_th * g:.2f} m/s²), window={window_size}")
    processed_data_dict = defaultdict(dict)
    for subject_id, sessions in data_dict.items():
        for session_id, df in sessions.items():
            df_copy = df.copy()
            for sensor, (min_val, max_val) in sensor_ranges.items():
                if sensor in df_copy.columns:
                    series = df_copy[sensor]
                    outliers_mask = (series < min_val) | (series > max_val)
                    clipped = series.clip(min_val, max_val)
                    smoothed = clipped.rolling(window=window_size, min_periods=1, center=True).mean()
                    series[outliers_mask] = smoothed[outliers_mask]
                    df_copy[sensor] = series
            processed_data_dict[subject_id][session_id] = df_copy
    return processed_data_dict



def analyze_fft_signal(data_dict, sensor='EDA', fs=32.0, log_scale=True, save_path=None):
    all_signals = []
    for subj_id, sessions in data_dict.items():
        for sess_id, df in sessions.items():
            if sensor in df.columns:
                sig = df[sensor].values.astype(np.float64)
                all_signals.append(sig)

    if not all_signals:
        print(f"No hay datos para el sensor '{sensor}'.")
        return

    full_signal = np.concatenate(all_signals)
    full_signal -= np.mean(full_signal)  # eliminar componente DC

    N = len(full_signal)
    freqs = np.fft.rfftfreq(N, d=1/fs)
    fft_vals = np.abs(np.fft.rfft(full_signal)) / N

    # Plot
    plt.figure(figsize=(10, 4))
    if log_scale:
        plt.semilogy(freqs, fft_vals)
    else:
        plt.plot(freqs, fft_vals)
    plt.title(f'FFT total - {sensor} (sin ventanas)')
    plt.xlabel('Frecuencia (Hz)')
    plt.ylabel('Magnitud (log)' if log_scale else 'Magnitud')
    plt.grid(True)
    plt.xlim(0, fs / 2)

    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"Imagen guardada: {save_path}")
    else:
        plt.show()


def plot_fft_with_multiple_cutoffs(data_dict, sensor='EDA', fs=32.0, extra_cutoffs=[0.2, 0.5, 1, 2, 4, 6, 8, 12, 15],  # puedes cambiar/añadir las frecuencias que quieras
    save_path=None):
    all_signals = []
    for subj_id, sessions in data_dict.items():
        for sess_id, df in sessions.items():
            if sensor in df.columns:
                all_signals.append(df[sensor].values.astype(np.float64))

    full_signal = np.concatenate(all_signals)
    full_signal -= np.mean(full_signal)
    N = len(full_signal)
    freqs = np.fft.rfftfreq(N, d=1/fs)
    fft_vals = np.abs(np.fft.rfft(full_signal)) / N

    plt.figure(figsize=(12, 5))
    plt.semilogy(freqs, fft_vals, label='FFT')
    for cutoff in extra_cutoffs:
        if cutoff < fs / 2:
            plt.axvline(cutoff, color='red', linestyle='--', alpha=0.4, label=f'{cutoff:.1f} Hz')
    plt.title(f'FFT - {sensor}')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Magnitude (log)')
    plt.grid(True)
    plt.xlim(0, fs / 2)
    #plt.legend(loc='upper right', fontsize=8, ncol=2)
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"Image saved: {save_path}")
    else:
        plt.show()



def plot_signals_before_after_filter(
    data_dict, subject_id, session_id, fs=32.0, path_to_save='./', t_max=20
):
    sensor_params = {
        'EDA': {'cutoff': 0.5, 'order': 2},
        'BVP': {'cutoff': 8.0, 'order': 4},
        'ACC_X': {'cutoff': 6.0, 'order': 4},
        'ACC_Y': {'cutoff': 6.0, 'order': 4},
        'ACC_Z': {'cutoff': 6.0, 'order': 4},
    }
    signals_to_plot = ['EDA', 'BVP', 'ACC_X', 'ACC_Y', 'ACC_Z']
    df = data_dict[subject_id][session_id]
    N = len(df)
    time = np.arange(N) / fs
    idx_max = N if t_max is None else min(N, int(fs * t_max))

    fig, axes = plt.subplots(len(signals_to_plot), 1, figsize=(14, 10), sharex=True)

    for i, sig in enumerate(signals_to_plot):
        if sig not in df.columns:
            axes[i].set_visible(False)
            continue
        orig = df[sig].values.astype(np.float64)[:idx_max]
        params = sensor_params[sig]
        nyquist = 0.5 * fs
        normal_cutoff = params['cutoff'] / nyquist
        b, a = butter(params['order'], normal_cutoff, btype='low', analog=False)
        try:
            filtered = filtfilt(b, a, df[sig].values.astype(np.float64))[:idx_max]
        except Exception as e:
            filtered = orig
            print(f"Error filtrando {sig}: {e}")
        residual = orig - filtered

        axes[i].plot(time[:idx_max], orig, 'r-', label='Original', linewidth=1)
        axes[i].plot(time[:idx_max], filtered, 'b--', label='Filtered', linewidth=2)
        axes[i].plot(time[:idx_max], residual, 'g:', label='Residual (Original-Filtered)', linewidth=1)
        axes[i].set_ylabel(sig)
        axes[i].legend(loc='upper right', fontsize=9)
        axes[i].grid(True)

    axes[-1].set_xlabel('Time (s)')
    plt.suptitle(f'Signals Before and After Low-pass Filter (Zoomed, t ≤ {t_max}s)\nSubject: {subject_id} | Session: {session_id}')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(f'{path_to_save}sub{subject_id}_session{session_id}_zoomed.png')




def apply_lowpass_filter(data_dict, selected_columns=None):
    fs = 32.0
    sensor_params = {
        'EDA': {'cutoff': 0.5, 'order': 2},
        'BVP': {'cutoff': 8.0, 'order': 4},
        'ACC_X': {'cutoff': 6.0, 'order': 4},
        'ACC_Y': {'cutoff': 6.0, 'order': 4},
        'ACC_Z': {'cutoff': 6.0, 'order': 4},
    }
    print('low pass filter params: ', sensor_params)
    filtered_data_dict = defaultdict(dict)
    for subject_id, sessions in data_dict.items():
        for session_id, df in sessions.items():
            df_copy = df.copy()
            for col in df_copy.columns:
                if selected_columns is None or col in selected_columns:
                    if col in sensor_params and np.issubdtype(df_copy[col].dtype, np.number):
                        params = sensor_params[col]
                        nyquist = 0.5 * fs
                        normal_cutoff = params['cutoff'] / nyquist
                        b, a = butter(params['order'], normal_cutoff, btype='low', analog=False)
                        try:
                            df_copy[col] = filtfilt(b, a, df_copy[col].values)
                        except ValueError as e:
                            print(f"Error in {col} in session {session_id} from subject {subject_id}: {e}")
            filtered_data_dict[subject_id][session_id] = df_copy
    return filtered_data_dict



def deal_with_outliers(data_dict, selected_columns=None, strategy=0):
    if strategy == 0:
        return data_dict
    elif strategy == 1: # rolling avg
        return apply_rolling_average(data_dict, selected_columns=selected_columns)
    elif strategy == 2:
        return apply_clipping(data_dict, clip_type='percentile', percs=(1, 99))
    elif strategy == 3:
        fixed_bounds = {
            'EDA': (0.01, 100),
            'BVP': (0, 1000),
            'ACC_X': (-78.5, 78.5),
            'ACC_Y': (-78.5, 78.5),
            'ACC_Z': (-78.5, 78.5),
        }
        return apply_clipping(data_dict, clip_type='fixed', fixed_bounds=fixed_bounds)
    elif strategy == 4:
        return preprocess_out_of_range_with_rolling(data_dict, window_size=32)
    elif strategy == 5:
        return apply_lowpass_filter(data_dict, selected_columns)
    else:
        print('Strategy not implemented yet...')
        return data_dict


def split_data_full_sessions(data_dict, train_ratio=0.8):
    train_dict = {}
    test_dict = {}
    for user, sessions in data_dict.items():
        session_keys = list(sessions.keys())
        num_sessions = len(session_keys)
        if num_sessions == 1:
            train_dict[user] = {session_keys[0]: sessions[session_keys[0]]}
            test_dict[user] = {}
        else:
            train_dict[user] = {}
            test_dict[user] = {}
            split_idx = max(1, int(num_sessions * train_ratio))  # al menos 1 en test
            train_sessions = session_keys[:split_idx]
            test_sessions = session_keys[split_idx:]
            for session in train_sessions:
                train_dict[user][session] = sessions[session]
            for session in test_sessions:
                test_dict[user][session] = sessions[session]
    return train_dict, test_dict


def get_distribution_labels(dataset):
    labels = [label.item() for label in dataset.labels]
    count_dict = Counter(labels)
    class_map = {
        CALM: "Calm",
        PRE_ATTACK: "Pre-attack",
        ATTACK: "Attack"
        #3: "Post-attack"
    }
    print("Class distribution in the dataset:")
    for class_id, count in sorted(count_dict.items()):
        print(f"  {class_map[class_id]} ({class_id}): {count} samples")

    plt.figure(figsize=(6, 4))
    plt.bar(
        [class_map[k] for k in count_dict.keys()],
        [count_dict[k] for k in count_dict.keys()],
        color="steelblue"
    )
    plt.title("Class Distribution in Aggressive Behavior Dataset", fontsize=12)
    plt.xlabel("Class", fontsize=10)
    plt.ylabel("Number of Samples", fontsize=10)
    plt.xticks(rotation=15)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()


def compute_normalization_stats(train_dict, bin_size=15, freq=32):
    all_data = []
    win_size = bin_size * freq
    for user_sessions in train_dict.values():
        for df in user_sessions.values():
            for i in range(0, len(df) - win_size, win_size):
                window = df.iloc[i:i + win_size].drop(columns=["Condition"])
                all_data.append(window.to_numpy())  # (win_size, num_features)
    all_data = np.concatenate(all_data, axis=0)  # (total_samples, num_features)
    mean = all_data.mean(axis=0)
    std = all_data.std(axis=0) + 1e-8  # Para evitar 0 div
    return mean, std


def get_features_from_dict(data_dict, bin_size=15, freq=32, mean=None, std=None):
    # Calculate the size of one observation bin and the prediction window in terms of datapoints
    win_size = bin_size * freq  # Observation bin size in number of datapoints
    output_dict = {}
    for main_key, sub_dict in data_dict.items():
        if main_key not in output_dict:
            output_dict[main_key] = {}
        for sub_key, df in sub_dict.items():
            if sub_key not in output_dict[main_key]:
                output_dict[main_key][sub_key] = {}
            df_subject = data_dict[main_key][sub_key]
            #print(f"key: {main_key}-{sub_key}, num. values in session: {len(df_subject)}")
            counter = 0 # Counter to keep track of the current bin
            windows_list = []
            labels_list = []
            agg_observed_list = []
            # Calculate the endpoint of the next window
            next_limit = counter * win_size + win_size
            # Loop to extract bins until the end of the session
            while (next_limit < len(df_subject)):
                init_win_f = (counter * win_size)  # Start of the current observation bin
                end_win_f = init_win_f + win_size  # End of the current observation bin
                init_win_l = end_win_f  # Start of the prediction window
                end_win_l = init_win_l + win_size  # End of the prediction window
                # Extract data for the observation bin
                window_data = df_subject.iloc[init_win_f:end_win_f]
                # Determine the maximum aggression value in the observation bin
                agg_observed = window_data.Condition.max()
                agg_observed_list.append(agg_observed)
                win_features = window_data.drop(columns=['Condition'])
                if mean is not None and std is not None:
                    win_features = (win_features - mean) / std
                windows_list.append(win_features)
                # Increment the bin counter and update the endpoint of the next window
                counter += 1
                next_limit = counter * win_size + win_size
                #print(f"Window: {counter}, added win_f: [{init_win_f}, {end_win_f}], win_l: [{init_win_l}, {end_win_l}]")
            #print(f"Total windows: {len(windows_list)}, num_labels: {len(labels_list)}")
            #print('')
            output_dict[main_key][sub_key] = {'features': windows_list, 'labels': agg_observed_list}
    #print('done...')
    return output_dict



class AggressiveBehaviorDataset(Dataset):
    def __init__(self, data_dict, tp=15, tf=15, bin_size=15, return_aggObsr=False):
        # tp: Observation time (s.)
        # tf: Prediction time (s.)
        # bin_size: bin size (s.)
        # self.data contains past windows (sequences of bins) with the signal data associated with each bin in the range (t-tp, t)
        # self.aggObs indicates the occurrence of an aggressive episode within each bin in the range (t-tp, t)
        # self.labels contains the label obtained from the prediction window associated with each past window,
        # indicating the occurrence of an aggressive eppisode in the range (t, t+tf).
        # sliding windows of size bin_size are used
        self.return_aggObsr = return_aggObsr
        self.return_onset = False
        self.data = []
        self.aggObs = []
        self.labels = []
        self.time_to_onset = []
        # number of bins in the past window
        self.sequence_size = (tp//bin_size)
        # number of bins in the prediction window
        self.prediction_sequence_size = (tf // bin_size)
        # For each user and session, group each sample of size bin_size into N sequences, where N = (tp / bin_size)
        for user, sessions in data_dict.items():
            for session, session_data in sessions.items():
                features = session_data['features']
                labels = session_data['labels']
                for i in range(len(features) - self.sequence_size - self.prediction_sequence_size + 1):
                    # Get the signal values for each bin within the observation window [t-tp, t)
                    windows = features[i:i+self.sequence_size]
                    data_tensor = torch.stack([torch.tensor(window.values.T, dtype=torch.float32) for window in windows])
                    self.data.append(data_tensor)
                    # Labels from the past [t−tp, t): check if there was an aggresive eppisode within the bins (aggObs)
                    win_labels = labels[i:i + self.sequence_size]
                    aggObsr_tensor = torch.stack([torch.tensor(win_l, dtype=torch.float32) for win_l in win_labels])
                    self.aggObs.append(aggObsr_tensor)

                    ##### new version: multi-class classification:
                    # - Attack: si hay ataque activo en t (last bin de aggObsr == 1)
                    # - Pre-attack: si no hay ataque en t y hay uno en [t, t+tf] (last aggObsr == 0 y sum prediction_labels != 0)
                    # - Post-attack: si no hay ataque en t ni futuro, pero uno terminó antes de t (last bin aggObsr == 0, sum prediction_labels != 0 y sum aggObrs != 0)
                    # - Calm: si no hay ataque en [t−tp, t+tf] (cualquier otro caso, es decir, sum aggObsr == 0 y sum prediction_bins == 0
                    # else... print wtf!
                    prediction_labels = labels[i + self.sequence_size:i + self.sequence_size + self.prediction_sequence_size]
                    last_bin = aggObsr_tensor[-1]
                    last_sum = last_bin.sum()
                    past_sum = aggObsr_tensor.sum()
                    future_sum = sum(torch.tensor(l, dtype=torch.float32).sum() for l in prediction_labels)
                    '''
                    # si 4 clases
                    if last_sum > 0:
                        label = 2  # ATAQUE
                    elif future_sum > 0:
                        label = 1  # PRE-ATAQUE
                    elif past_sum > 0:
                        label = 3  # POST-ATAQUE
                    elif past_sum+future_sum == 0:
                        label = 0  # NORMAL
                    else:
                        print("WTF condition — check")
                        print(f"last_sum: {last_sum}, past_sum: {past_sum}, future_sum: {future_sum}")  
                    '''
                    # si 3 clases
                    if last_sum > 0:
                        label = ATTACK  # ATAQUE
                    elif future_sum > 0:
                        label = PRE_ATTACK  # PRE-ATAQUE
                    else:
                        label = CALM  # NORMAL

                    label_tensor = torch.tensor(label, dtype=torch.long)
                    self.labels.append(label_tensor)

                    '''
                    ##### previous version: binary classification, agg. episode prediction.
                    # check if there was an aggressive episode (aggObs) in the prediction interval (t, t+tf)
                    prediction_label = np.max(labels[i + self.sequence_size: i + self.sequence_size + self.prediction_sequence_size])
                    label_tensor = torch.tensor(prediction_label, dtype=torch.float32)
                    self.labels.append(label_tensor)
                    '''
                    # Calcular el tiempo hasta el siguiente ataque (onset)
                    time_to_onset = -1  # -1 = no hay episodio futuro
                    for j, future_label in enumerate(prediction_labels):
                        if torch.tensor(future_label).sum() > 0:
                            time_to_onset = j * bin_size  # segundos hasta el ataque
                            break
                    self.time_to_onset.append(time_to_onset)
        print('done.')


    def __setaggobsr__(self, flag):
        self.return_aggObsr = flag

    def __setonset__(self, flag):
        self.return_onset = flag

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        if self.return_aggObsr:
            return self.data[idx], self.aggObs[idx], self.labels[idx]
        elif self.return_onset:
            return self.data[idx], self.time_to_onset[idx], self.labels[idx]
        else:
            return self.data[idx], self.labels[idx]



def undersample_binary_classes(data_list, label_list, seed=42):
    data_array = np.array(data_list)
    label_array = np.array(label_list)

    idx_pos = np.where(label_array == 1)[0]
    idx_neg = np.where(label_array == 0)[0]

    np.random.seed(seed)
    sampled_neg = np.random.choice(idx_neg, size=len(idx_pos), replace=False)

    balanced_idx = np.concatenate([idx_pos, sampled_neg])
    np.random.shuffle(balanced_idx)

    balanced_data = [data_array[i] for i in balanced_idx]
    balanced_labels = [torch.tensor(label_array[i], dtype=torch.long) for i in balanced_idx]

    print(f"Undersampling applied: {len(idx_pos)} pos / {len(sampled_neg)} neg samples")
    return balanced_data, balanced_labels



### Only calm and attack samples for pretrain feature extractor
class AggressiveBehaviorDatasetExtreme(Dataset):
    def __init__(self, data_dict, tp=15, tf=15, bin_size=15, balanced=True):
        # tp: Observation time (s.)
        # tf: Prediction time (s.)
        # bin_size: bin size (s.)
        # self.data contains past windows (sequences of bins) with the signal data associated with each bin in the range (t-tp, t)
        # self.labels contains the label obtained from the prediction window associated with each past window,
        # indicating the occurrence of an aggressive episode in the range (t, t+tf).
        # sliding windows of size bin_size are used
        self.data = []
        self.labels = []
        # number of bins in the past window
        self.sequence_size = (tp//bin_size)
        # number of bins in the prediction window
        self.prediction_sequence_size = (tf // bin_size)
        raw_data = []
        raw_labels = []
        # For each user and session, group each sample of size bin_size into N sequences, where N = (tp / bin_size)
        for user, sessions in data_dict.items():
            for session, session_data in sessions.items():
                features = session_data['features']
                labels = session_data['labels']
                for i in range(len(features) - self.sequence_size - self.prediction_sequence_size + 1):
                    # Get the signal values for each bin within the observation window [t-tp, t)
                    windows = features[i:i+self.sequence_size]
                    # Labels from the past [t−tp, t): check if there was an aggresive eppisode within the bins (aggObs)
                    win_labels = labels[i:i + self.sequence_size]
                    ##### new version: multi-class classification:
                    # - Attack: si hay ataque activo en t (last bin de aggObsr == 1)
                    # - Pre-attack: si no hay ataque en t y hay uno en [t, t+tf] (last aggObsr == 0 y sum prediction_labels != 0)
                    # - Post-attack: si no hay ataque en t ni futuro, pero uno terminó antes de t (last bin aggObsr == 0, sum prediction_labels != 0 y sum aggObrs != 0)
                    # - Calm: si no hay ataque en [t−tp, t+tf] (cualquier otro caso, es decir, sum aggObsr == 0 y sum prediction_bins == 0
                    # else... print wtf!
                    prediction_labels = labels[i + self.sequence_size:i + self.sequence_size + self.prediction_sequence_size]
                    aggObsr_tensor = torch.stack([torch.tensor(win_l, dtype=torch.float32) for win_l in win_labels])
                    last_bin = aggObsr_tensor[-1]
                    last_sum = last_bin.sum()
                    future_sum = sum(torch.tensor(l, dtype=torch.float32).sum() for l in prediction_labels)
                    '''
                    # si 4 clases
                    if last_sum > 0:
                        label = 2  # ATAQUE
                    elif future_sum > 0:
                        label = 1  # PRE-ATAQUE
                    elif past_sum > 0:
                        label = 3  # POST-ATAQUE
                    elif past_sum+future_sum == 0:
                        label = 0  # NORMAL
                    else:
                        print("WTF condition — check")
                        print(f"last_sum: {last_sum}, past_sum: {past_sum}, future_sum: {future_sum}")  
                    '''
                    # si 3 clases
                    if last_sum > 0:
                        label = ATTACK  # ATAQUE
                    elif future_sum > 0:
                        label = PRE_ATTACK  # PRE-ATAQUE
                    else:
                        label = CALM  # NORMAL

                    if label == ATTACK or label == CALM:
                        if label == ATTACK: label = 1 # binary, pos class
                        label_tensor = torch.tensor(label, dtype=torch.long)
                        #self.labels.append(label_tensor)
                        raw_labels.append(label)
                        data_tensor = torch.stack([torch.tensor(window.values.T, dtype=torch.float32) for window in windows])
                        #self.data.append(data_tensor)
                        raw_data.append(data_tensor)

        if balanced:
            self.data, self.labels = undersample_binary_classes(raw_data, raw_labels)
        else:
            self.data = raw_data
            self.labels = [torch.tensor(l, dtype=torch.long) for l in raw_labels]
            print(f"No undersampling applied. Total samples: {len(self.labels)}")

        print('done.')
        print('done.')

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]




def plot_windows_from_dataset(dataset, class_names, save_path, n_samples_per_class=5, tp=300, channel_names=None,
                              highlight_secs=15):
    print("Visualizando señales por clase...")

    if channel_names is None:
        channel_names = [f"Ch {i}" for i in range(dataset[0][0].shape[1])]

    class_indices = {i: [] for i in range(len(class_names))}
    for idx in range(len(dataset)):
        data, label = dataset[idx]
        label = int(label.item()) if isinstance(label, torch.Tensor) else int(label)
        if label in class_indices and len(class_indices[label]) < n_samples_per_class:
            class_indices[label].append(idx)

    samples_per_class = {
        c: [dataset[i][0] for i in idxs]
        for c, idxs in class_indices.items() if len(idxs) > 0
    }

    fig, axs = plt.subplots(len(class_names), n_samples_per_class,
                            figsize=(n_samples_per_class * 4, len(class_names) * 2.5), sharex=True, sharey='row')
    if len(class_names) == 1:
        axs = np.expand_dims(axs, axis=0)

    for row_idx, (class_idx, samples) in enumerate(samples_per_class.items()):
        for col_idx, sample in enumerate(samples):
            if isinstance(sample, torch.Tensor):
                sample = sample.numpy()
            ax = axs[row_idx, col_idx]

            # Time axis (t=-tp to t=0)
            n_subwindows = sample.shape[0]
            step = tp // n_subwindows
            time_axis = np.arange(-tp, 0, step)

            # Highlight first and last highlight_secs (optional)
            ax.axvspan(-tp, -tp + highlight_secs, color='gray', alpha=0.1)
            ax.axvspan(-highlight_secs, 0, color='gray', alpha=0.1)

            for ch in range(sample.shape[1]):
                ax.plot(time_axis, sample[:, ch], label=channel_names[ch], linewidth=0.8, alpha=0.8)

            if row_idx == 0:
                ax.set_title(f"Sample {col_idx + 1}")
            if col_idx == 0:
                ax.set_ylabel(class_names[class_idx])


    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='center right', bbox_to_anchor=(1.01, 0.5), title="Canales", fontsize="small")
    fig.suptitle("Señales por clase", fontsize=14)
    plt.tight_layout(rect=[0, 0, 0.98, 0.95])
    plt.savefig(save_path)
    plt.close()
    print(f"Saved en {save_path}")


