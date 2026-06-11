import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt

# cube shape: (K, M, N) = (fast-time, slow-time, antennes)
K = 64    # fast-time → range bins
M = 128   # slow-time → Doppler bins
N = 64    # antennes  → angle bins

#Aanpasbare variabelen
scene_nr            = 366
range_bin           = 10
n_iter              = 1000
step_size           = 0.1
sigma               = 0.68
STRONG_MARGIN_DB    = 10        # dB boven ruisvloer om een angle bin als sterk te beschouwen
V_MAX               = 20.0      # max unambigueuze radiale snelheid [m/s]
LAMBDA_LOW          = 20        # lambda in verwachte target-cellen
LAMBDA_HIGH         = 1000      # lambda achtergrond
ANNO_WINDOW         = 2         # ±angle bins rondom sterke kolom om annotatie te zoeken


# Standaarddeviatie radiale snelheid (m/s) per doeltype voor Gaussiaanse lambda
SIGMA_V     = {1: 10.0,   # auto        — breed, hoge snelheid mogelijk
               2:  1.5,   # voetganger  — langzaam
               3:  4.0,   # fietser     — matig
               4:  2.0}   # dier        — langzaam


# inladen van data: cube, annotaties, dither
alle_cubes              = np.load("C:\\Users\\cees\\Desktop\\BEP\\Groep_B\\alle_cubes_LH.npy")
alle_annotatie_maskers  = np.load("C:\\Users\\cees\\Desktop\\BEP\\Groep_B\\alle_annotatie_maskers_LH.npy", allow_pickle=True)
dither_slice = np.load(f"C:\\Users\\cees\\Desktop\\BEP\\Groep_B\\Gen_Data_1bb9fcdc00ae439a98e499850043d81c_bin10.npy")


#----------------------------FUNCTIES------------------------------

def to_db(mat, floor_db=-40):
    mag = 20 * np.log10(np.abs(mat) + 1e-10)
    return np.clip(mag, mag.max() + floor_db, None)

def fx(value, s):
    """CDF van standaard normaalverdeling: Φ(value/s)"""
    return norm.cdf(value / s)

def fxprime(value, s):
    """Afgeleide van CDF: φ(value/s)/s"""
    return norm.pdf(value / s) / s

def log_likelihood(G_pred, d, y, s):
    """Log-likelihood van 1-bit metingen y gegeven voorspelling G_pred"""
    xr = G_pred.real + d.real
    xi = G_pred.imag + d.imag
    LYR = (np.where(y.real > 0, np.log10(fx(xr, s) + 1e-10), 0) +
           np.where(y.real < 0, np.log10(1 - fx(xr, s) + 1e-10), 0))
    LYI = (np.where(y.imag > 0, np.log10(fx(xi, s) + 1e-10), 0) +
           np.where(y.imag < 0, np.log10(1 - fx(xi, s) + 1e-10), 0))
    return np.sum(LYR + LYI)

def gradient_likelihood(G_pred, d, y, s):
    """Gradient van log-likelihood"""
    xr = G_pred.real + d.real
    xi = G_pred.imag + d.imag
    grad_r = (np.where(y.real > 0,
                        fxprime(xr, s) / (fx(xr, s) + 1e-10), 0) +
              np.where(y.real < 0,
                        -fxprime(xr, s) / (1 - fx(xr, s) + 1e-10), 0))
    grad_i = (np.where(y.imag > 0,
                        fxprime(xi, s) / (fx(xi, s) + 1e-10), 0) +
              np.where(y.imag < 0,
                        -fxprime(xi, s) / (1 - fx(xi, s) + 1e-10), 0))
    return grad_r + 1j * grad_i

def soft_threshold_vec(xi, p_vec):
    """Per-element ST: exp(j·∠xi) · ReLU(|xi| - p_vec)"""
    return np.exp(1j * np.angle(xi)) * np.maximum(np.abs(xi) - p_vec, 0)

#-------GROUND TRUTH--------------------------------------

# pakken van juiste cube (fast-time, slow-time, antennes)
cube       = np.array(alle_cubes[scene_nr], dtype=complex)

# FFT over fast-time om in range-domein te komen
cube_range = np.fft.fft(cube, axis=0) / np.sqrt(K)

# pakken van juiste range bin, nu een matrix van (slow-time, antennes) = (M, N) bij bepaalde range bin
G = cube_range[range_bin, :, :]

# Ground Truth X, unitaire 2D DFT van G — centered: 0-Doppler en 0-angle in het midden
X_centered = np.fft.fftshift(np.fft.fft2(G)/np.sqrt(M*N))  # (128, 64) also confirm the accuracy of the shift

#------DITHER-------------------------------------------------------------------------

# Dither inladen en omzetten naar tijddommein
d                   = - (np.fft.ifft2(np.fft.ifftshift(dither_slice)) * np.sqrt(M * N))  # inverse 2D FFT van dither naar tijddomein, met shift voor juiste positionering in Doppler-angle domein
d_uncentered        = d
d0_uncentered       = d_uncentered[0, :] # shape (N,)

#-------------EERSTE RIJ G FFT-------------------------------------------------------------------

# Eerste rij van G pakken voor FFT
g0                  = G[0, :]
g0_fft_angle        = np.fft.fft(g0) / np.sqrt(N)
g0_fft_angle_db     = to_db(g0_fft_angle)   # voor display

# Adaptieve drempel: histogram-modus van de magnitudes = ruisvloer, + vaste marge
_amp                = np.abs(g0_fft_angle)
_counts, _edges     = np.histogram(_amp, bins=50)
_noise              = (_edges[:-1] + _edges[1:])[np.argmax(_counts)] / 2
threshold           = 20 * np.log10(_noise + 1e-10) + STRONG_MARGIN_DB  # dB, per scene
indexen_strong_w_d  = np.where(20 * np.log10(_amp + 1e-10) > threshold)[0]

#------------MATRIX NAAR 1-BIT-------------------------------------------------------------

G_w_d   = G + d_uncentered   # d is (M, N),
y_quant = np.sign(G_w_d.real) + 1j * np.sign(G_w_d.imag)


#------------lambda-grid opstellen-------------------------------------------------------------


# Annotatie per angle-bin bij deze range-bin: shape (N,), waarden 0/1/2/3
anno_at_range = alle_annotatie_maskers[scene_nr][range_bin]  # → shape (N,)

# Snelheid (m/s) per ongecentreerd Doppler-bin (uncentered FFT)
# bin 0 = stilstaand, bin M/2 = -V_MAX, bin M-1 ≈ -deltaV
_dop_idx    = np.arange(M)
v_dop       = np.where(_dop_idx < M // 2,
                 _dop_idx       * V_MAX / (M // 2),
                 (_dop_idx - M) * V_MAX / (M // 2))   # shape (M,)

# Annotatiebins omzetten van gecentreerd → ongecentreerd (annotaties zijn in gecentreerde ruimte)
annotated_unc = {(int(k_c) + N // 2) % N: int(anno_at_range[k_c])
                 for k_c in np.where(anno_at_range != 0)[0]}

# Initiële schatting van het ongecentreerde angle-Doppler spectrum,
# gebruikt om binnen het Gaussiaanse zoekvenster de werkelijke piek te vinden
X_init = np.fft.fft2(y_quant) / np.sqrt(M * N)

#start matrix lambda grid
lambda_grid = np.full((M, N), LAMBDA_HIGH, dtype=float)

# Annotatiebins omzetten van gecentreerd → ongecentreerd (annotaties zijn in gecentreerde ruimte)
annotated_unc = {(int(k_c) + N // 2) % N: int(anno_at_range[k_c])
                 for k_c in np.where(anno_at_range != 0)[0]}


for col in indexen_strong_w_d:
    # Zoek dichtstbijzijnde annotatie binnen ±ANNO_WINDOW bins (circulair)
    best_label = 0
    best_dist  = ANNO_WINDOW + 1
    for k_u_anno, label_val in annotated_unc.items():
        dist = min(abs(k_u_anno - int(col)), N - abs(k_u_anno - int(col)))
        if dist <= ANNO_WINDOW and dist < best_dist:
            best_dist  = dist
            best_label = label_val

    if best_label > 0:
        # Normaalverdeling bepaalt alleen het zoekvenster (±2σ) van plausibele Doppler-bins
        sigma_v     = SIGMA_V.get(best_label, 10.0)
        search_mask = np.abs(v_dop) <= 2 * sigma_v   # ±2σ ≈ 95% van de verdeling

        # Binnen dat venster: zoek de werkelijke piek in het initiële spectrum
        mag_col    = np.abs(X_init[:, col])
        masked_mag = np.where(search_mask, mag_col, -np.inf)
        peak_bin   = int(np.argmax(masked_mag))

        # Alleen piek ±1 Doppler-bin krijgt lage lambda (voorkomt meerdere pieken door leakage)
        for offset in (-1, 0, 1):
            lambda_grid[(peak_bin + offset) % M, col] = LAMBDA_LOW
    else:
        # Sterke kolom maar geen annotatie in de buurt: uniforme hoge lambda
        lambda_grid[:, col] = LAMBDA_HIGH


#------------estimation met dither-------------------------------------------------------------


G_est                       = np.zeros((M, N), dtype=complex)
G_est[0,:]                  = g0

for t in range(n_iter):
    step_t                  = step_size / np.sqrt(t + 1)
    grad                    = gradient_likelihood(G_est, d_uncentered, y_quant, sigma)
    G_est                   = G_est + step_t * grad
    G_est[0,:]              = g0
    X_est_uncentered        = np.fft.fft2(G_est) / np.sqrt(M * N) #hier shift weggehaald
    X_est_thr_uncentered    = soft_threshold_vec(X_est_uncentered, lambda_grid * step_t)
    G_est                   = np.fft.ifft2(X_est_thr_uncentered) * np.sqrt(M * N)
    G_est[0,:]              = g0

X_hat                       = np.fft.fft2(G_est) / np.sqrt(M * N)
X_hat_centered              = np.fft.fftshift(X_hat)  # terug naar centered voor vergelijking met X_centered

#-------estimation zonder dither------------------------------------------------
# Identiek aan bovenstaande loop, maar d_uncentered = 0
# Zo gebruikt zowel de kwantisatie (G_w_d = G + 0) als de gradient d = 0

d_uncentered_no_d           = np.zeros((M, N), dtype=complex)   # geen dither
G_w_d_no_d                  = G + d_uncentered_no_d             # = G
y_quant_no_d                = np.sign(G_w_d_no_d.real) + 1j * np.sign(G_w_d_no_d.imag)
G_est_no_d                  = np.zeros((M, N), dtype=complex)
G_est_no_d[0, :]            = g0

for t in range(n_iter):
    step_t                  = step_size / np.sqrt(t + 1)
    grad                    = gradient_likelihood(G_est_no_d, d_uncentered_no_d, y_quant_no_d, sigma)
    G_est_no_d              = G_est_no_d + step_t * grad
    G_est_no_d[0, :]        = g0
    X_est_unc_no_d          = np.fft.fft2(G_est_no_d) / np.sqrt(M * N)
    X_est_thr_unc_no_d      = soft_threshold_vec(X_est_unc_no_d, lambda_grid * step_t)
    G_est_no_d              = np.fft.ifft2(X_est_thr_unc_no_d) * np.sqrt(M * N)
    G_est_no_d[0, :]        = g0

X_hat_no_d                  = np.fft.fft2(G_est_no_d) / np.sqrt(M * N)
X_hat_centered_no_d         = np.fft.fftshift(X_hat_no_d)


#----------------------------PLOTS--------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
ext = [-N//2, N//2, M//2, -M//2]  # [links, rechts, onder, boven] in bins

db_X     = to_db(X_centered)
db_G     = to_db(X_hat_centered_no_d)
db_X_hat = to_db(X_hat_centered)
db_D     = to_db(dither_slice)

# Eén gedeelde dB-schaal voor alle subplots
vmin = min(d.min() for d in (db_X, db_G, db_X_hat, db_D))
vmax = max(d.max() for d in (db_X, db_G, db_X_hat, db_D))

plot_data = [
    (axes[0, 0], db_X,     'Ground truth |X|'),
    (axes[1, 0], db_D,     'Dither |Q|'),
    (axes[0, 1], db_X_hat, 'Estimation with dither |$\hat{{X}}$ + Q|'),
    (axes[1, 1], db_G,     'Estimation without dither |$\hat{{X}}$|'),
]

for ax, data, title in plot_data:
    im = ax.imshow(data, aspect='auto', cmap='viridis', extent=ext, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_xlabel('Angle')
    ax.set_ylabel('Doppler')

fig.colorbar(im, ax=axes, label='dB', shrink=0.8, pad=0.08)
fig.subplots_adjust(hspace=0.3, wspace=0.3, right=0.75)
plt.show()
