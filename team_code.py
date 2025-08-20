#!/usr/bin/env python

# Edit this script to add your team's code. Some functions are *required*, but you can edit most parts of the required functions,
# change or remove non-required functions, and add your own functions.

################################################################################
#
# Optional libraries, functions, and variables. You can change or remove them.
#
################################################################################

import joblib
import numpy as np
import os
from sklearn.model_selection import StratifiedKFold
from sklearn.base import BaseEstimator, ClassifierMixin
import torch.nn as nn 
from fastai.data.core import DataLoaders
from scipy.signal import  butter, filtfilt, iirnotch, resample_poly, ellipord, sosfiltfilt, iirfilter
from tsai.basics import *
from tsai.all import *
from fastai.callback.all import *
from fastai.vision.all import *
from fastai.metrics import RocAucBinary
from fastai.callback.tracker import ReduceLROnPlateau, EarlyStoppingCallback, SaveModelCallback
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from math import gcd
from functools import lru_cache

import torch
from scipy import signal
from scipy.interpolate import interp1d
from scipy.stats import zscore
from adamp import AdamP
from helper_code import *
import fastai
import wfdb.processing as wp
### -> may be required on CUDA systems, even when running on CPU only
import torch.distributed as dist

SEG_SEC = 5
TARGET_FS = 200
BANDPASS = (1.0, 47.0)
###
################################################################################
#
# Required functions. Edit these functions to add your code, but do not change the arguments for the functions.
#
################################################################################

# Train your models. This function is *required*. You should edit this function to add your code, but do *not* change the arguments
# of this function. If you do not train one of the models, then you can return None for the model.

# Train your model.
def train_model(data_folder, model_folder, verbose=True):
    """
    Train an InceptionTime model on time series data using an 80/20 split.
    
    Args:
        data_folder (str): Path to the folder containing the data records.
        model_folder (str): Path to the folder where the trained model will be saved.
        verbose (bool): If True, print training progress and metrics.
    
    Returns:
        None
    """

    # Get all records
    all_records = find_records(data_folder)
    
    if verbose:
        print(f"Total records before filtering: {len(all_records)}")
    
    # Filter records based on source and signal length
    valid_records = []
    valid_labels = []
    valid_groups = []
    
    for record in all_records:
        record_path = os.path.join(data_folder, record)
        _, source = extract_features(record_path)
        
        # Skip if source is 'PTB-XL' or signal length < 1000
        if  source == '': # source == 'PTB-XL' or
            continue
        
        # Get label
        label = load_label(record_path)
        
        # Get subject ID
        subject_id = get_subject_id(record_path)
        
        valid_records.append(record)
        valid_labels.append(label)
        valid_groups.append(subject_id)
    
    valid_records = np.array(valid_records)
    valid_labels  = np.array(valid_labels)
    valid_groups  = np.array(valid_groups)
    
    if verbose:
        print(f"Records after filtering: {len(valid_records)}")
    
    if len(valid_records) == 0:
        raise ValueError("No valid records remain after filtering.")
    
    # Set up 5-fold cross-validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # Device configuration
    print(f"Number of GPUs available: {torch.cuda.device_count()}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cv_results = []
    # Perform 5-fold CV
    for fold, (train_idx, test_idx) in enumerate(skf.split(valid_records, valid_labels, groups=valid_groups)):
        if verbose:
            print(f"\nTraining Fold {fold + 1}/5")
        
        # Create train and test datasets for this fold
        train_records = [valid_records[i] for i in train_idx]
        test_records = [valid_records[i] for i in test_idx]
        train_dataset = PatientDatasetWFDB(data_folder, train_records)
        test_dataset = PatientDatasetWFDB(data_folder, test_records)

        # Create DataLoaders
        train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True, pin_memory=True, num_workers=16, drop_last=True)
        test_loader = DataLoader(test_dataset, batch_size=256, shuffle=True, pin_memory=True, num_workers=16, drop_last=True)
        
        # Set device for loaders
        train_loader.device = device
        test_loader.device = device

        data = DataLoaders(train_loader, test_loader, device=device)

        # Initialize and train the model
        model = TSC(random_state=42, epochs_freeze=5, epochs_fine_tune=25, fine_tune=True)
        model.fit(data)
        
        # Collect metrics for each epoch
        for epoch in range(len(model.model.recorder.values)):
            # Get metrics from learner.recorder
            train_loss = model.model.recorder.values[epoch][0]  # Train loss
            valid_loss = model.model.recorder.values[epoch][1]  # Validation loss
            valid_acc  = model.model.recorder.values[epoch][2] # Validation accuracy (or other metric)
            
            # Store results
            cv_results.append({
                'Fold': fold + 1,
                'Epoch': epoch + 1,
                'Train_Loss': train_loss,
                'Valid_Loss': valid_loss,
                'Valid_Accuracy': valid_acc
            })
        # Save model for this fold
        os.makedirs(model_folder, exist_ok=True)
        torch.save(model.model.state_dict(), os.path.join(model_folder, f"{fold+1}.pth"))
        # Save results to CSV after each fold
    results_df = pd.DataFrame(cv_results)
    results_path = os.path.join(model_folder, 'cv_results_with_ptb_bounded_bce.csv')
    results_df.to_csv(results_path, index=False)

class PenalizedBCELoss(nn.Module):
    def __init__(self, quantile=0.95):
        """
        Args:
            quantile: Quantile for dynamic threshold (default: 0.95)
        """
        super().__init__()
        self.base_bce = nn.BCEWithLogitsLoss(reduction='mean')
        self.quantile = quantile
    
    def forward(self, predictions, targets):
        """
        Calculate BCE loss with extra penalty for false negatives
        Args:
            predictions: Model outputs (logits)
            targets: Ground truth (0 or 1)
        Returns:
            loss: Combined loss value
        """
        # Calculate basic BCE loss
        base_loss   = self.base_bce(predictions, targets)
        predictions = torch.sigmoid(predictions)
        # Compute the 95th percentile threshold for predictions
        # 95th percentile of predictions
        percentile_95 = torch.quantile(predictions, 0.95)
        # Boolean mask: FN below 95th percentile
        is_positive = (targets == 1)
        is_pred_below_percentile = (predictions < percentile_95)
        is_fn_below_95th = is_positive &  is_pred_below_percentile
        # Penalty: sum or mean (up to you)
        fn_penalty = is_fn_below_95th.float().sum()
        # Combine base loss with false negative penalty
        total_loss = 0.66*base_loss + 0.33*torch.sum(fn_penalty)
        return total_loss
    
# Custom model to squeeze the output
class InceptionTimeWrapper(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        # Add batch normalization for the input (c_in channels)
        self.bn = nn.BatchNorm2d(c_in)
        self.inception_time = InceptionTime(c_in, c_out)
    
    def forward(self, x):
        # Apply batch normalization to the input
        x = self.bn(x)
        # Pass through InceptionTime
        out = self.inception_time(x)
        return out.squeeze(-1)
    

class FeatureMuensterModel(nn.Module):
    def __init__(self, c_in=12, feature_dim=2, inference=False):
        super().__init__()
        self.bn = nn.BatchNorm1d(c_in)
        self.net = load_learner("./revasc_mimic/7.pkl").model
        self.net.fc = nn.Linear(128, 1)
        self.feature_fc1 = nn.Linear(1 + feature_dim, 3)
        self.feature_fc2 = nn.Linear(3, 1)
        self.relu = nn.LeakyReLU(negative_slope=0.01)
        self.feature_weight = 1.0  # Weight factor for features
        self.inference=inference
    def forward(self, x):
        x0 = self.bn(x[0])
        out = self.net(x0)
        if self.inference==True:
            combined = torch.cat([out.squeeze(1), self.feature_weight * x[1]], dim=-1)
        else:
            combined = torch.cat([out, self.feature_weight * x[1]], dim=-1)
        out = self.relu(self.feature_fc1(combined))
        out = self.feature_fc2(out)
        return out.squeeze(-1)

# TSC class from the notebook
class TSC(BaseEstimator, ClassifierMixin):
    def __init__(self, random_state=42, epochs_freeze=5, epochs_fine_tune=25, fine_tune=False):
        self.model = None
        self.classes_ = np.array([0, 1])
        self.random_state = random_state
        self.epochs_freeze    = epochs_freeze        
        self.epochs_fine_tune = epochs_fine_tune        
        self.tfms = [None, TSClassification()]
        self.fine_tune = fine_tune


    def fit(self, data):
        if self.fine_tune==False:
            net = InceptionTimeWrapper(12, 1)  # 12 input channels, 1 output class
        else:
            net = FeatureMuensterModel()
            
            # load_learner(os.path.join("/home/arnaudbis/OneDrive/official_physionet_2025/python_1st_muenster/revasc_mimic/7.pkl")).model
            # net.fc = torch.squeeze(nn.Linear(128, 1))
        self.model = Learner(data, 
                            net, 
                            metrics=[AccumMetric(compute_challenge_score, invert_arg=True)], 
                            loss_func=PenalizedBCELoss(),
                            cbs=[
                                EarlyStoppingCallback(min_delta=0.0, patience=10, comp=np.less), 
                                ReduceLROnPlateau(monitor='valid_loss', comp=np.less, patience=2, factor=10, min_lr=4e-6, reset_on_fit=True), 
                                ShowGraphCallback(), 
                                SaveModel(monitor='valid_loss', fname='best')]
        )
        self.model.freeze()
        self.model.fit_one_cycle(self.epochs_freeze, 1e-2, div=5, div_final=100, pct_start=0.99)
        self.model.unfreeze()
        self.model.fit_one_cycle(self.epochs_fine_tune, 5e-3, div=5, div_final=1000, pct_start=0.5)
        return self
    
    def export(self, path):
        self.model.export(path)

    def load(self, path):
        self.model = load_learner(path, cpu=False)


# Load your trained models. This function is *required*. You should edit this function to add your code, but do *not* change the
# arguments of this function. If you do not train one of the models, then you can return None for the model.
def load_model(model_folder, verbose):
    """
    Load a trained model from the model folder for a specific fold.
    
    Args:
        model_folder (str): Path to the folder containing saved model weights.
        fold (int): Fold number to load (e.g., 0 for '0.pt').
        fine_tune (bool): Whether to use muenster_model (True) or InceptionTimeWrapper (False).
        device (str): Device to load the model on ('cuda' or 'cpu').
    
    Returns:valid_acc
        model: Loaded model ready for inference.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Initialize the model
    results       = pd.read_csv('model/cv_results_with_ptb_bounded_bce.csv')
    best_per_fold = results.groupby('Fold').apply(lambda x: x.loc[x['Valid_Accuracy'].idxmax()]).reset_index(drop=True)
    top_3_folds   = best_per_fold.sort_values(by='Valid_Accuracy', ascending=False).head(3)

    model = []
    for i in top_3_folds['Fold']:
        # Load saved weights
        m = FeatureMuensterModel()
        m.load_state_dict(torch.load(os.path.join(model_folder, f"{int(i)}.pth"), map_location=device))
        m.to(device)
        m.eval()  # Set to evaluation mode
        model.append(m)
    return model

# Run your trained model. This function is *required*. You should edit this function to add your code, but do *not* change the
# arguments of this function.
def run_model(record, model, verbose, n_runs=5, threshold=0.5):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    features, _ = extract_features(record)

    signal = load_signals(record)

    # NaN guards
    if np.isnan(features[0]):
        features[0] = 40.0
    if np.isnan(features[1]):
        features[1] = 0.0

    features_t = torch.tensor([features], dtype=torch.float32, device=device)

    # Make sure we can iterate models (supports single model or list/tuple)
    models = model if isinstance(model, (list, tuple)) else [model]

    # Collect per-run averaged probs (averaged over models each run)
    run_probs = []

    with torch.no_grad():
        for _ in range(n_runs):
            # Random segmentation each time
            ecg = preprocessing(signal[0], signal[1]['fs'])
            ecg_t = torch.tensor(ecg, dtype=torch.float32).unsqueeze(0).to(device)

            # Ensemble over models for this run
            model_probs = []
            for m in models:
                p = torch.sigmoid(m((ecg_t, features_t))).detach().cpu().numpy()
                model_probs.append(p)

            # Average over models for this run
            run_probs.append(np.mean(model_probs, axis=0))

    # Average over the n stochastic runs
    probability_output = np.mean(run_probs, axis=0)

    # Threshold the final averaged probability
    binary_output = (probability_output >= threshold).astype(int)

    return binary_output, probability_output
################################################################################
#
# Optional functions. You can change or remove these functions and/or add new functions.
#
################################################################################
def get_subject_id(record_path):
    # Example: Assume record name contains subject ID, e.g., "subject123_record1"
    # Replace with actual logic to extract subject ID from record_path
    return os.path.basename(record_path).split('_')[0]


@lru_cache(maxsize=None)
def _bp_sos(fs, low=BANDPASS[0], high=BANDPASS[1], order=3):
    return signal.butter(order, [low, high], btype='bandpass', fs=fs, output='sos')

def _zscore_inplace(x: np.ndarray):
    mu = float(x.mean(dtype=np.float64))
    sigma = float(x.std(dtype=np.float64))
    x -= mu
    x /= (sigma if sigma > 1e-6 else 1e-6)


def preprocessing(recording, fs, seg_sec=SEG_SEC, target_fs=TARGET_FS, random_crop=True):
    """
    recording: np.array shape [12, L]
    returns: np.array shape [12, seg_len]
    """
    rec = np.asarray(recording.T, dtype=np.float32, order="C")

    # bandpass (zero-phase)
    rec = signal.sosfiltfilt(_bp_sos(fs), rec, axis=-1)

    # resample to target_fs using exact rational ratio
    if fs != target_fs:
        g = gcd(int(target_fs), int(fs))
        up, down = int(target_fs // g), int(fs // g)
        rec = resample_poly(rec, up, down, axis=-1)

    # crop/pad to seg_len
    seg_len = int(seg_sec * target_fs)
    L = rec.shape[-1]
    if L >= seg_len:
        s = np.random.randint(L - seg_len + 1) if random_crop else (L - seg_len) // 2
        rec = rec[..., s:s + seg_len]
    else:
        rec = np.pad(rec, ((0, 0), (0, seg_len - L)), mode="reflect")

    # z-score per ECG
    _zscore_inplace(rec)
    return rec.astype(np.float32)
# ----------------------
# Data augmentation (train-only) from ecgfounder_kd_student_teacher
# ----------------------
# Regularization knobs
LEAD_DROPOUT_P  = 0.1       # probability to zero-out each lead during training
TIME_MASKS      = 2         # number of temporal masks (SpecAugment-style)
TIME_MASK_PCT   = 0.06      # each mask covers ~6% of the window
AMP_JITTER_STD  = 0.0       # multiplicative amplitude jitter ~ N(1, std)
GAUSS_NOISE_STD = 0.02      # additive white noise std (post z-score)

def _lead_dropout(ecg: np.ndarray, p: float) -> np.ndarray:
    if p <= 0: 
        return ecg
    mask = (np.random.rand(ecg.shape[0]) > p).astype(np.float32)
    if mask.sum() == 0:  # keep at least one lead
        mask[np.random.randint(ecg.shape[0])] = 1.0
    return ecg * mask[:, None]

def _time_mask(ecg: np.ndarray, pct: float) -> np.ndarray:
    L = ecg.shape[-1]
    w = max(1, int(L * pct))
    s = np.random.randint(0, max(1, L - w + 1))
    ecg[..., s:s+w] = 0.0
    return ecg

def augment_train(ecg: np.ndarray) -> np.ndarray:
    # Lead dropout
    ecg = _lead_dropout(ecg, LEAD_DROPOUT_P)
    # Time masks
    for _ in range(TIME_MASKS):
        ecg = _time_mask(ecg, TIME_MASK_PCT)
    # Amplitude jitter 
    if AMP_JITTER_STD > 0:
        scale = 1.0 + np.random.normal(0.0, AMP_JITTER_STD, size=(ecg.shape[0], 1)).astype(np.float32)
        ecg = ecg * scale
    # Add small Gaussian noise 
    if GAUSS_NOISE_STD > 0:
        ecg = ecg + np.random.normal(0.0, GAUSS_NOISE_STD, size=ecg.shape).astype(np.float32)
    return ecg


###########
# Dataset #
###########
# PatientDatasetWFDB as provided
class PatientDatasetWFDB(Dataset):
    def __init__(self, data_folder, records, transform=None):
        self.data_folder = data_folder
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]
        record_path = os.path.join(self.data_folder, record)
    
        # Extract the features and label for each record
        data = load_signals(record_path)
        features, source = extract_features(record_path)
        
        ecg = preprocessing(data[0], data[1]['fs'])
        ecg = augment_train(ecg)
        if self.transform != None:
            ecg = self.transform(ecg)
        if source == '':
            label = 0
        else:
            label = load_label(record_path)

        if np.isnan(features[0]):
            features[0] = 40.0
        if np.isnan(features[1]):
            features[1] = 0.0

        # sample = {'features': torch.tensor(features), 'signal': torch.tensor(ecg), 'label': torch.tensor(label)}
        return (torch.tensor(ecg).to(dtype=torch.float32), torch.tensor(features).to(dtype=torch.float32)), torch.tensor(label).to(dtype=torch.float32)
    
# Extract your features.
def extract_features(record):
    header = load_header(record)
    age = get_age(header)
    sex = get_sex(header)
    source = get_variable(header, '# Source:')
    one_hot_encoding_sex = np.zeros(1, dtype=bool)
    if sex == 'Female':
        one_hot_encoding_sex[0] = 0
    elif sex == 'Male':
        one_hot_encoding_sex[0]= 1

    features = np.concatenate(([age], one_hot_encoding_sex))

    return np.asarray(features, dtype=np.float32), source[0]

def extract_features_extended(record):
    header = load_header(record)

    # Extract the age from the record.
    age = get_age(header)
    age = np.array([age])

    # Extract the sex from the record and represent it as a one-hot encoded vector.
    sex = get_sex(header)
    sex_one_hot_encoding = np.zeros(3, dtype=bool)
    if sex.casefold().startswith('f'):
        sex_one_hot_encoding[0] = 1
    elif sex.casefold().startswith('m'):
        sex_one_hot_encoding[1] = 1
    else:
        sex_one_hot_encoding[2] = 1

    # Extract the source from the record (but do not use it as a feature).
    source = get_source(header)

    # Load the signal data and fields. Try fields.keys() to see the fields, e.g., fields['fs'] is the sampling frequency.
    signal, fields = load_signals(record)
    channels = fields['sig_name']

    # Reorder the channels in case they are in a different order in the signal data.
    reference_channels = ['I', 'II', 'III', 'AVR', 'AVL', 'AVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
    num_channels = len(reference_channels)
    signal = reorder_signal(signal, channels, reference_channels)

    # Compute two per-channel features as examples.
    signal_mean = np.zeros(num_channels)
    signal_std = np.zeros(num_channels)

    for i in range(num_channels):
        num_finite_samples = np.sum(np.isfinite(signal[:, i]))
        if num_finite_samples > 0:
            signal_mean[i] = np.nanmean(signal)
        else:
            signal_mean = 0.0
        if num_finite_samples > 1:
            signal_std[i] = np.nanstd(signal)
        else:
            signal_std = 0.0

    # Return the features.

    return age, sex_one_hot_encoding, source, signal_mean, signal_std
import torch
from torch.utils.data import DataLoader, ConcatDataset

# Step 1: Efficiently compute mean and std in a single pass
def compute_cohort_stats_efficient(dataset):
    loader = DataLoader(
        dataset,
        batch_size=1024,  # Large batch size for efficiency
        shuffle=False,
        num_workers=16,
        pin_memory=True
    )

    n = 0
    mean = 0.0
    M2 = 0.0  # For Welford's online algorithm

    for batch in loader:
        data,_ = batch  # Adjust key based on dataset structure
        batch_size = data.size(0)

        # Welford's algorithm for running mean and variance
        for i in range(batch_size):
            x = data[i].float()  # Ensure float for precision
            n += 1
            delta = x - mean
            mean += delta / n
            delta2 = x - mean
            M2 += delta * delta2

    # Final mean and std
    mean = mean.mean() if mean.dim() > 0 else mean
    std = torch.sqrt(M2 / n).mean() if M2.dim() > 0 else torch.sqrt(M2 / n)
    return np.array(mean), np.array(std)

# Step 2: Define lightweight normalization transform
class NormalizeTransform:
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, sample):
        data = sample
        data = (data - self.mean) / (self.std + 1e-8)  # Avoid division by zero
        sample = data
        return sample

def sigmoid_focal_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2,
    reduction: str = "mean",
) -> torch.Tensor:
    """
    Loss used in RetinaNet for dense detection: https://arxiv.org/abs/1708.02002.

    Args:
        inputs (Tensor): A float tensor of arbitrary shape.
                The predictions for each example.
        targets (Tensor): A float tensor with the same shape as inputs. Stores the binary
                classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
        alpha (float): Weighting factor in range [0, 1] to balance
                positive vs negative examples or -1 for ignore. Default: ``0.25``.
        gamma (float): Exponent of the modulating factor (1 - p_t) to
                balance easy vs hard examples. Default: ``2``.
        reduction (string): ``'none'`` | ``'mean'`` | ``'sum'``
                ``'none'``: No reduction will be applied to the output.
                ``'mean'``: The output will be averaged.
                ``'sum'``: The output will be summed. Default: ``'none'``.
    Returns:
        Loss tensor with the reduction option applied.
    """
    # Original implementation from https://github.com/facebookresearch/fvcore/blob/master/fvcore/nn/focal_loss.py

    if not (0 <= alpha <= 1) and alpha != -1:
        raise ValueError(f"Invalid alpha value: {alpha}. alpha must be in the range [0,1] or -1 for ignore.")


    p = torch.sigmoid(inputs)
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    # Check reduction option and return loss accordingly
    if reduction == "none":
        pass
    elif reduction == "mean":
        loss = loss.mean()
    elif reduction == "sum":
        loss = loss.sum()
    else:
        raise ValueError(
            f"Invalid Value for arg 'reduction': '{reduction} \n Supported reduction modes: 'none', 'mean', 'sum'"
        )
    return loss


class ChallengeLoss(nn.Module):
    def __init__(self, fraction_capacity=0.05, seed=12345):
        super(ChallengeLoss, self).__init__()
        self.fraction_capacity = fraction_capacity
        self.seed = seed
        if seed is not None:
            torch.manual_seed(seed)

    def forward(self, preds, target):
        # Ensure predictions are probabilities
        outputs = torch.sigmoid(preds).float()
        labels = target.float()
        
        # Check data consistency
        assert len(labels) == len(outputs), f"Labels and outputs length mismatch: {len(labels)} vs {len(outputs)}"
        num_instances = len(labels)
        capacity = int(self.fraction_capacity * num_instances)
        
        # Ensure capacity is valid
        if capacity == 0 or capacity >= num_instances:
            raise ValueError(f"Invalid capacity: {capacity} for {num_instances} instances")
        
        # Sort outputs in descending order
        device = preds.device
        _, ordered_idx = torch.sort(outputs, descending=True)
        ordered_labels = labels[ordered_idx]
        
        # Compute confusion matrix components
        selected   = ordered_labels[:capacity]
        unselected = ordered_labels[capacity:]
        
        tp = torch.sum(selected == 1).float()
        fp = torch.sum(selected == 0).float()
        fn = torch.sum(unselected == 1).float()
        tn = torch.sum(unselected == 0).float()
        
        # Compute TPR and return loss as 1 - TPR
        if tp + fn > 0:
            tpr = tp / (tp + fn)
            loss = torch.tensor(1.0, device=device, requires_grad=True) - tpr
        else:
            # Handle edge case where tp + fn == 0
            loss = torch.tensor(float('nan'), device=device, requires_grad=True)
        
        return loss
