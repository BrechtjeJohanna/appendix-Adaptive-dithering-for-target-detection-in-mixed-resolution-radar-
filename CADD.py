import os
import numpy as np
import matplotlib.pyplot as plt

# ─── Radar parameters ────────────────────────────────────────────────────
C = 299_792_458
F_CARRIER = 77e9
LAMBDA_C = C / F_CARRIER #3.90 mm
T_SPACING = 3.58e-3 / 128  # PRI ≈ 27.97 μs PAS AAN MET WAT CEES EN HUUG HEBBEN ZODAT HET CONSISTENT IS
NFT, NANT, NST = 64, 64, 128

# ─── Paden ───────────────────────────────────────────────────────────────
INPUT_DIR  = '/Users/juliagoedhart/Downloads'
OUTPUT_DIR = '/Users/juliagoedhart/Downloads'

# ─── Mappings ────────────────────────────────────────────────────────────
LABEL_TO_CATEGORY = {
    1: 'vehicle',
    2: 'pedestrian',
    3: 'bicycle',
    4: 'animal',
}

'''Wordt niet meer gebruikt, nu harde threshold op -40 dB'''
# def cfar(magnitude, n_guard=2, n_train=8, pfa=0.3):
#     alpha = (2 * n_train) * (pfa**(-1 / (2 * n_train)) - 1)
#     # Totale padding aan elke kant: guard-zone + trainingsvenster
#     pad   = n_guard + n_train
#     m     = np.concatenate([magnitude[-pad:], magnitude, magnitude[:pad]])
#     cs    = np.r_[0, np.cumsum(m)]
#     i     = np.arange(pad, pad + len(magnitude))
#     noise = (cs[i - n_guard] - cs[i - n_guard - n_train] +
#              cs[i + n_guard + n_train + 1] - cs[i + n_guard + 1]) / (2 * n_train)
#     # Adaptieve drempel per bin
#     drempel = alpha * noise
#     det   = np.where(magnitude > drempel)[0]
#     # Behoud alleen lokale maxima binnen de guard-zone
#     peaks = [d for d in det if all(magnitude[d] >= magnitude[e]
#                                    for e in det if 0 < abs(e - d) <= n_guard)]
#     return np.array(peaks, dtype=int), drempel


def find_object_bins_with_fallback(mask, target_range_bin, max_radius=5):
    """    Zoekt geannoteerde angle bins in de opgegeven range bin (GEKOZEN_RANGE_BIN) van de mask.
    Als de doelrange bin leeg is, wordt stapsgewijs gezocht in nabijgelegen
    range bins tot een straal van max_radius.

    Parameters
    ----------
    mask             : ndarray  2D annotatiemask [range_bins, angle_bins]
    target_range_bin : int      Gewenste range bin om eerst te doorzoeken
    max_radius       : int      Maximale zoekstraal in range bins bij fallback

    Returns
    -------
    object_bins : ndarray  Indices van geannoteerde angle bins
    used_rb     : int      Range bin waarin de annotaties gevonden zijn"""

    object_bins = np.where(mask[target_range_bin] != 0)[0] # Zoek geannoteerde hoek-bins op de gewenste range bin
    if len(object_bins) > 0:
        return object_bins, target_range_bin
    # Fallback: zoek stapsgewijs in nabijgelegen range bins (links en rechts) als de range bin geen targets bevat
    for dr in range(1, max_radius + 1):
        for sign in (-1, +1):
            rb = target_range_bin + sign * dr
            if 0 <= rb < mask.shape[0]:
                ob = np.where(mask[rb] != 0)[0]
                if len(ob) > 0:
                    return ob, rb
    return np.array([], dtype=int), target_range_bin



#soms is de target range bin in het masker leeg — geen annotaties. Deze functie zoekt dan in nabijgelegen range bins.
def snap_to_local_peak(angle_domain_slice, mask_angle_bin, window=3): #beter 3 naar links en 3 naar rechts, beetje mee spelen
    """
    Zoek het werkelijke magnitude-maximum in een venster van ±window angle-bins
    rondom de mask-aangegeven positie. Dit corrigeert kleine mask/data-misalignment
    en garandeert dat het Doppler-target op een sterke reflector wordt geplaatst.
    """
    magnitude = np.abs(angle_domain_slice)
    N = len(magnitude)
    lo = max(0, mask_angle_bin - window)
    hi = min(N, mask_angle_bin + window + 1)
    local_peak = lo + int(np.argmax(magnitude[lo:hi]))
    return local_peak


def hallucinate_from_first_slice_v3(first_chirp_slice, first_chirp_raw, mask, target_range_bin, stats,
                                     num_chirps=128, snap_window=3):
    """
    - Voor elke geannoteerde angle uit de mask: snap naar het lokale magnitude-maximum
      in de eerste chirp (binnen ±snap_window). Dit lost mask/data-misalignment op.
    - Het label komt nog steeds uit de mask (semantische info), de plaatsing volgt
      de echte reflector.
    """
    angle_domain_slice = first_chirp_slice.astype(np.complex128)
    magnitude = np.abs(angle_domain_slice)

    # # Clutter-niveau via CFAR
    # _, drempel_lijn = cfar(magnitude)
    # alpha_cfar = (2 * 8) * (0.3**(-1 / (2 * 8)) - 1)
    # clutter_vloer = np.median(drempel_lijn / alpha_cfar)

    # VAste clutter-dremple op -40dB onder de piek, gebruikt in plaats van CFAR
    vaste_db = -40
    clutter_vloer = 10 ** (vaste_db / 20)  # Vaste dB onder de piek als vloer


    # Object bins met fallback op nabije range-bins
    mask_object_bins, effective_range_bin = find_object_bins_with_fallback(
        mask, target_range_bin, max_radius=5
    )

    # Statische achtergrond met fasejitter (smalle band rond DC i.p.v. perfect spike)
    scene_angle = np.tile(angle_domain_slice, (num_chirps, 1))
    phase_jitter = np.exp(1j * np.random.normal(0, 0.05, scene_angle.shape))
    scene_angle = scene_angle * phase_jitter

    ruis = (np.random.normal(0, clutter_vloer * 0.1, scene_angle.shape) +
            1j * np.random.normal(0, clutter_vloer * 0.1, scene_angle.shape))
    scene_angle += ruis

    n = np.arange(num_chirps) #Slow-time index van [0 , ..., 127]
    target_list = []
    used_actual_bins = set()  # voorkomt dubbele overschrijving van dezelfde kolom

    for mask_bin in mask_object_bins:
        label = int(mask[effective_range_bin][mask_bin])
        cat = LABEL_TO_CATEGORY.get(label)
        if cat is None:
            continue

        # Snap naar werkelijke piek in eerste chirp
        actual_bin = snap_to_local_peak(first_chirp_raw, mask_bin, window=snap_window)

        # Als deze piek al gebruikt is door een eerder mask-bin, gebruik dan
        # de op-één-na-sterkste piek (om losse targets niet te laten samenvallen).
        if actual_bin in used_actual_bins:
            # Maak het al-gebruikte bin tijdelijk klein in een lokale kopie en zoek opnieuw
            magn_copy = magnitude.copy()
            for ub in used_actual_bins:
                magn_copy[ub] = 0
            lo = max(0, mask_bin - snap_window)
            hi = min(len(magn_copy), mask_bin + snap_window + 1)

            # Nieuw: check of er nog vrije bins zijn in het venster
            if np.all(magn_copy[lo:hi] == 0):
                print(f"  ⚠ Geen vrije bin voor target op mask_bin {mask_bin}, overgeslagen")
                continue

            actual_bin = lo + int(np.argmax(magn_copy[lo:hi]))

        used_actual_bins.add(actual_bin)

        # Trek snelheid uit specifieke verdeling
        v = np.random.normal(stats[cat]['mu'], stats[cat]['sigma'])
        doppler = np.exp(-1j * (4 * np.pi / LAMBDA_C) * v * n * T_SPACING)

        # Overschrijf de werkelijke piek-kolom met de Doppler-roterende versie
        scene_angle[:, actual_bin] = doppler * angle_domain_slice[actual_bin]

        dop_bin = int(round((-2 * v / LAMBDA_C) * T_SPACING * num_chirps))
        target_list.append({
            'type': cat, 'label': label,
            'range_bin': effective_range_bin,
            'mask_angle_bin': int(mask_bin),
            'actual_angle_bin': int(actual_bin),
            'angle_shift': int(actual_bin - mask_bin),
            'v': float(v), 'doppler_bin': dop_bin,
            'magnitude_at_actual': float(magnitude[actual_bin]),
            'magnitude_at_mask': float(magnitude[mask_bin]),
        })

    return scene_angle, target_list, effective_range_bin


'''Dit is dus om die 200 dither signalen met elkaar te combineren als het goed is 02/06'''
if __name__ == "__main__":
    print("Laden van inputs…")
    cubes  = np.load(os.path.join(INPUT_DIR, 'alle_cubes_LH.npy'), mmap_mode='r')
    masks  = np.load(os.path.join(INPUT_DIR, 'alle_annotatie_maskers_LH.npy'))
    tokens = np.load(os.path.join(INPUT_DIR, 'alle_tokens_LH.npy'))

    # WORDT NERGENS MEER GEBRUIKT DUS KUNNEN WE OOK WEGHALEN?
    # index_data = np.load(os.path.join(INPUT_DIR, 'first_st_angle_per_bin/first_st_angle_per_bin_index.npz'), allow_pickle=True)
    # top_bins_plat = np.reshape(index_data['top_bins'], (-1,))
    
# ─── LENGTE EN DIMENSIE CHECK ───────────────────────────────────────────
    print("\n[DIMENSIE CHECK]")
    print(f"  -> Cubes shape:  {cubes.shape}  | Lengte: {len(cubes)}")
    print(f"  -> Masks shape:  {masks.shape}  | Lengte: {len(masks)}")
    print(f"  -> Tokens shape: {tokens.shape}  | Lengte: {len(tokens)}")
    
    assert len(cubes) == len(masks) == len(tokens), "Fout: de arrays hebben niet dezelfde lengte!"
    print("  ✓ Alles matcht perfect qua lengte!\n")
    # ────────────────────────────────────────────────────────────────────────
    '''Uit de snelheid distributie'''
    # - bicycle        : n=  106, μ=   1.83 m/s, σ=   2.25
    # - pedestrian     : n= 1989, μ=   0.99 m/s, σ=   0.54
    # - vehicle        : n= 3451, μ=   2.54 m/s, σ=   4.18



    N = len(tokens)
    stats = {
        'bicycle':    {'mu': 1.83, 'sigma': 2.25},
        'pedestrian': {'mu': 0.99,   'sigma': 0.54},
        'vehicle':    {'mu': 2.54, 'sigma': 4.18},
        'animal':     {'mu': 0.0,   'sigma': 0.0},
    }

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # SPECIFIEKE SAMPLE INDEXEN DIE JE WIL BEKIJKEN
    TARGET_SAMPLE_INDICES = {200, 342, 400}

    print(f"\nVerwerken, transformeren en gemiddelde berekenen gestart...")

    for i in range(N):
        sample_idx = i #is dus nu gewoon i in plaats van i//4, want we willen de specifieke samples 200, 342 en 400 bekijken, en die staan op index 200, 342 en 400 in de array en we werken niet meer met 1616
        if sample_idx not in TARGET_SAMPLE_INDICES:
            continue

        token = str(tokens[i])
        
        # ─── DYNAMISCHE RANGE BIN SELECTIE PER SCENE ─────────────────────────
        if i == 400:
            GEKOZEN_RANGE_BIN = 28  # Matcht met Cees/Huug voor scene 400
        elif i == 342:
            GEKOZEN_RANGE_BIN = 18  # Matcht met Cees/Huug voor scene 342
        else:
            GEKOZEN_RANGE_BIN = 18  # Fallback voor andere scenes (zoals 200)
            
        AANTAL_RUNS = 200  # Aantal voorspellingen om te gemiddelden
        # ─────────────────────────────────────────────────────────────────────

        # Zet eenmalig de seed buiten de 200-runs loop voor reproduceerbaarheid, 
        # maar NIET erin, zodat de snelheid per run kan variëren.
        np.random.seed(abs(hash(token)) % (2**32))

        # Diagnose
        unique_labels = np.unique(masks[i][GEKOZEN_RANGE_BIN]) #welke categorieen zitten er in deze range bin, dus welke targets, en hoeveel per categorie
        n_object_bins_at_target = int(np.count_nonzero(masks[i][GEKOZEN_RANGE_BIN]))
        print(f"\n  [GEMIDDELDE RUNS] Index {i:>4d} (Sample {sample_idx}) -> Token: {token}")
        print(f"     Gekozen Range Bin={GEKOZEN_RANGE_BIN} | "
              f"Aantal runs={AANTAL_RUNS} | "
              f"unique labels @ row={unique_labels} | "
              f" aantal object bins @ row={n_object_bins_at_target} "
              f")")

        # ─── Nu fft precies zoals huug en cees dat ook doen ───────
        # 1. Pas de Range-FFT toe over axis=0 (fast-time)
        cube_complex = cubes[i].astype(complex)
        cube_range = np.fft.fft(cube_complex, axis=0) / np.sqrt(64)

        # 2. SNIJ DE GEWENSTE RANGE BIN ERUIT (Matrix G van 128x64) in  Range Slow time en Antenna domain want alleen 1d fft gedaan
        G_echt = cube_range[GEKOZEN_RANGE_BIN, :, :]

        # 3. Bereken de Doppler-Angle map via 2D-FFT en shift BEIDE assen
        echte_angle = np.fft.fftshift(np.fft.fft(G_echt, axis=1) / np.sqrt(NANT), axes=1)
        echte_doppler_2d = np.fft.fft(echte_angle, axis=0) / np.sqrt(NST)
        echte_doppler_shifted = np.fft.fftshift(echte_doppler_2d, axes=0) #Nu shiften dus doppler as 
        damap_echt = np.abs(echte_doppler_shifted) #om het te kunnen plotten, doen huug en cees ook

        # 4. Pak de eerste chirp slice uit de zojuist gemaakte G_echt matrix
        # 4. Eerste chirp: ongeschift voor snap-logica, geshifted als input voor hallucination
        first_chirp_raw   = np.fft.fft(G_echt[0, :]) / np.sqrt(NANT)
        first_chirp_slice = np.fft.fftshift(first_chirp_raw)
        # ─────────────────────────────────────────────────────────────────────

        # 1. Maak een 3D matrix om alle 200 Doppler-maps (magnitudes) in op te slaan
        # Shape: (200, 128, 64) -> [run, doppler, angle]
        alle_runs_magnitude = np.zeros((AANTAL_RUNS, NST, NANT))
        alle_gegenereerde_targets = []

        print(f"     -> Starten van {AANTAL_RUNS} runs voor Monte Carlo pixel-selectie...")

        # ─── DE 200 RUNS LUS ─────────────────────────────────────────────────
        for run in range(AANTAL_RUNS):
            gen_scene_tijd, targets, effective_rb = hallucinate_from_first_slice_v3(
            first_chirp_slice, first_chirp_raw, masks[i], GEKOZEN_RANGE_BIN, stats, snap_window=10
        )
            
            if len(targets) > 0:
                alle_gegenereerde_targets.extend(targets)

            # FFT naar Doppler en angle, precies zoals bij de echte data en Huug en Cees doen, zodat we een eerlijke vergelijking hebben
            # Corrigeer dit binnen de 200 runs lus:
            gen_doppler_2d = np.fft.fft(gen_scene_tijd, axis=0) / np.sqrt(NST)
            gen_doppler_shifted = np.fft.fftshift(gen_doppler_2d, axes=0)
            # gen_doppler_shifted = np.flip(gen_doppler_shifted, axis=0)#omdat aan het begin - staat in plaats van plus of andersom maar dat wordt nu aangepast
            # Sla de magnitude (of amplitude) op van deze specifieke run
            alle_runs_magnitude[run, :, :] = np.abs(gen_doppler_shifted)

        # ─── MONTE CARLO PIXEL-SELECTIE ──────────────────────────────────────
        # Genereer voor ELKE pixel (128x64) een willekeurig run-indexcijfer tussen 0 en 199
        random_run_indices = np.random.randint(0, AANTAL_RUNS, size=(NST, NANT))

        # Gebruik geavanceerde NumPy-indexering om per pixel de waarde uit de gekozen run te pakken
        grid_doppler, grid_angle = np.indices((NST, NANT))
        damap_gen_final = alle_runs_magnitude[random_run_indices, grid_doppler, grid_angle]
        # ─────────────────────────────────────────────────────────────────────


        # ─── HIER WORDT GEPRINT WELKE TARGETS HIJ ZIET PER PLOT ──────────────
        print(f"\n[TARGETS VOOR SAMPLE {sample_idx}] Token: {token}")
        if len(alle_gegenereerde_targets) == 0:
            print("  ⚠ Geen targets gevonden in het masker voor deze range bin.")
        else:
            geziene_bins = set()
            for t in alle_gegenereerde_targets:
                if t['mask_angle_bin'] not in geziene_bins:
                    geziene_bins.add(t['mask_angle_bin'])
                    print(f"  ✓ Target: {t['type']:<12s} | Moet in Angle Bin: {t['mask_angle_bin']}")
        # ─────────────────────────────────────────────────────────────────────


        # Plot generatie (Aangepast naar de nieuwe 'damap_gen_final')
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        echt_db = 20 * np.log10(damap_echt + 1e-10)
        gen_db  = 20 * np.log10(damap_gen_final + 1e-10)

        im0 = axes[0].imshow(echt_db, aspect='auto', cmap='jet', extent=[-32, 32, -64, 63])
        axes[0].set_title(f"Echte Data - Doppler-Angle Map\n(Token: {token} | Bin: {GEKOZEN_RANGE_BIN})")
        axes[0].set_xlabel("Angle Bins")
        axes[0].set_ylabel("Doppler Bins")
        fig.colorbar(im0, ax=axes[0], label='Intensiteit (dB)')

        im1 = axes[1].imshow(gen_db, aspect='auto', cmap='jet', extent=[-32, 32, -64, 63])
        axes[1].set_title(f"Gegenereerde Data (Monte Carlo van {AANTAL_RUNS} runs)\nSnelheid willekeurig | Gekozen Bin: {GEKOZEN_RANGE_BIN}")
        axes[1].set_xlabel("Angle Bins")
        axes[1].set_ylabel("Doppler Bins")
        fig.colorbar(im1, ax=axes[1], label='Intensiteit (dB)')

        # Markeer alle unieke geplaatste hoek-bins (verticale lijnen)
        unieke_actual_bins = set(t['actual_angle_bin'] for t in alle_gegenereerde_targets)
        for actual_bin in unieke_actual_bins:
            actual_disp_x = actual_bin - 32
            axes[1].axvline(actual_disp_x, color='lime', linestyle='--', linewidth=0.8, alpha=0.7)

        plt.tight_layout()
        plot_path = os.path.join(OUTPUT_DIR, f"Gemiddelde_Vergelijking_{token}_bin{GEKOZEN_RANGE_BIN}.png")
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"     ✓ Plot opgeslagen: {plot_path}")


if effective_rb != GEKOZEN_RANGE_BIN:
    print(f"  ⚠ Fallback: mask leeg op bin {GEKOZEN_RANGE_BIN}, "
          f"targets gevonden op bin {effective_rb}")
    
    print(f"\nKlaar! De gemiddelde vergelijkingsplots staan in je Downloads map.")

