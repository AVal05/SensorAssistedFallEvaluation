"""Device sensor model: resampling to the device ODR and LSB quantization / saturation.
Applied to every training dataset so the model sees what the real IMU would output."""
import numpy as np
from fractions import Fraction
from scipy.signal import resample_poly

DPS = np.pi / 180.0


def resample(x, fs_in, fs_out):
    """Polyphase resampling with scipy's default anti-alias FIR (axis 0)."""
    if abs(fs_in - fs_out) < 1e-9:
        return np.asarray(x, float)
    r = Fraction(fs_out / fs_in).limit_denominator(1000)
    return resample_poly(np.asarray(x, float), r.numerator, r.denominator, axis=0)


def to_lsb(acc_g, gyr_rad, imu):
    """Physical units -> int16 counts exactly as the IMU registers would report (round + saturate)."""
    a = np.clip(np.round(acc_g / imu["accel_sens_g_per_lsb"]), -32768, 32767).astype(np.int16)
    g = np.clip(np.round(gyr_rad / DPS / imu["gyro_sens_dps_per_lsb"]), -32768, 32767).astype(np.int16)
    return a, g


def from_lsb(a_lsb, g_lsb, imu):
    """int16 counts -> g and rad/s. The C runtime uses the identical scale factors (fd_config.h)."""
    return (a_lsb.astype(np.float64) * imu["accel_sens_g_per_lsb"],
            g_lsb.astype(np.float64) * imu["gyro_sens_dps_per_lsb"] * DPS)


def device_model(acc_g, gyr_rad, fs_in, imu):
    """Resample to the configured ODR, then pass through int16 quantization/saturation."""
    fs = float(imu["odr_hz"])
    acc = resample(acc_g, fs_in, fs); gyr = resample(gyr_rad, fs_in, fs)
    n = min(len(acc), len(gyr))
    a_lsb, g_lsb = to_lsb(acc[:n], gyr[:n], imu)
    return a_lsb, g_lsb
