"""
Per sample:
  1. 2D FFT op de RUWE cube over fast-time (→ range) en antenna (→ angle).
     Slow-time blijft slow-time. Output: (range, slow-time, angle).
  2. Pak alle slow time slices → (range, angle).
  3. Voor elke top-K range bin (uit top_bins_index.npz): pak die rij uit
     de (range, angle) plak → (angle,) vector en sla 'm op.
  4. Sla ook de hele 2D-FFT'd cube op (alle samples in één bestand).
"""
import os
import numpy as np

# ─── Config ──────────────────────────────────────────────────────────────
INPUT_DIR    = '/Users/juliagoedhart/Downloads'
OUTPUT_DIR   = '/Users/juliagoedhart/Downloads'
RAW_CUBES_FN = 'alle_cubes_uncompensated.npy'
TOKENS_FN    = 'alle_tokens_uncompensated.npy'
INDEX_FN     = 'top_range_bins/top_bins_index.npz'
OUT_SUBDIR   = 'first_st_angle_per_bin'
FFT_CUBES_FN = 'alle_cubes_2d_fft_uncompensated.npy'

NFT, NST, NANT      = 64, 128, 64
EXPECTED_CUBE_SHAPE = (NFT, NST, NANT)

AX_FT, AX_ST, AX_ANT = 0, 1, 2
ST_INDEX             = 0


def fft_cube_2d(cube_complex):
    """2D FFT over fast-time en antenna; slow-time onaangetast.
       Unitair genormaliseerd (matcht U_M/U_N groepscode)."""
    out  = np.fft.fftn(cube_complex, axes=(AX_FT, AX_ANT))
    out /= np.sqrt(NFT * NANT)
    # out  = np.fft.fftshift(out, axes=AX_ANT)  # Schrijf de hoeken naar het midden, anders niet logisch in document Input_difusie_model_training_all_1616_128_64.npy
    return out


# ─── Hoofdscript ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Laden van inputs…")
    raw_cubes = np.load(os.path.join(INPUT_DIR, RAW_CUBES_FN), mmap_mode='r')
    tokens    = np.load(os.path.join(INPUT_DIR, TOKENS_FN))
    idx       = np.load(os.path.join(OUTPUT_DIR, INDEX_FN), allow_pickle=True)

    top_bins   = idx['top_bins']
    idx_tokens = idx['tokens']

    print(f"  raw cubes : {raw_cubes.shape}  dtype={raw_cubes.dtype}")
    print(f"  tokens    : {tokens.shape}")
    print(f"  top_bins  : {top_bins.shape}")

    N, TOP_K = top_bins.shape

    assert raw_cubes.shape[0] == N
    assert raw_cubes.shape[1:] == EXPECTED_CUBE_SHAPE, (
        f"Verwachte cube-shape {EXPECTED_CUBE_SHAPE} maar kreeg "
        f"{raw_cubes.shape[1:]}."
    )
    for i in range(N):
        assert str(tokens[i]) == str(idx_tokens[i]), (
            f"Token mismatch bij i={i}: cubes-token={tokens[i]} ≠ "
            f"index-token={idx_tokens[i]}"
        )

    out_dir = os.path.join(OUTPUT_DIR, OUT_SUBDIR)
    os.makedirs(out_dir, exist_ok=True)

    # De regel `filenames_out = []` is hier WEGGEHAALD.
    # WAAROM: We maken geen losse bestanden meer aan, dus we hoeven ook geen lijst met bestandsnamen bij te houden.

    # 1. Allocate array voor alle FFT cubes (blijft hetzelfde)
    all_fft_cubes = np.zeros((N, NFT, NST, NANT), dtype=np.complex64)
    all_selected_slice_0 = np.zeros((N, TOP_K, NANT), dtype=np.complex64)

    # ─── AANPASSING 1: VERZAMELMATRIX INITIALISEREN ───────────────────────
    # WAAROM: Omdat we alle geselecteerde 2D-matrices (128x64) in één bestand willen stoppen,
    # moeten we vóór de loop een lege matrix in het geheugen reserveren met de juiste totale vorm:
    # (Aantal samples, Aantal top-bins, Slow-time slots, Angle bins) -> (N, TOP_K, 128, 64)
    all_selected_matrices = np.zeros((N, TOP_K, NST, NANT), dtype=np.complex64)
    # ─────────────────────────────────────────────────────────────────────

    for i in range(N):
        token = str(tokens[i])

        # 1. FFT over fast-time en antenna
        cube     = np.asarray(raw_cubes[i], dtype=np.complex64)
        fft_cube = fft_cube_2d(cube)

        # Bewaar de hele FFT cube (blijft hetzelfde)
        all_fft_cubes[i] = fft_cube.astype(np.complex64)

        # 2. We pakken per top-bin de data over ALLE slow-time slots
        # De regel `per_sample_files = []` is hier WEGGEHAALD om dezelfde reden als filenames_out.
        
        for r in range(TOP_K):
            rb         = int(top_bins[i, r])
            st_matrix  = fft_cube[rb, :, :]
            all_selected_slice_0[i, r, :] = st_matrix[ST_INDEX, :]
            # ─── AANPASSING 2: DIRECT IN DE MATRIX SCHRIJVEN ───────────────
            # WAAROM: In plaats van een unieke bestandsnaam te maken en de 2D-matrix direct met 
            # `np.save()` naar de harde schijf te schrijven, zetten we de data nu op de exacte 
            # juiste index-positie (Meting `i`, Rank `r`) in onze grote verzamelmatrix.
            all_selected_matrices[i, r, :, :] = st_matrix.astype(np.complex64)
            # ─────────────────────────────────────────────────────────────────

        if (i + 1) % 10 == 0 or i == N - 1 or i == 341:
            print(f"  [{i+1:>4d}/{N}] {token} → bins {top_bins[i].tolist()}")

    # Sla alle complete FFT cubes op (blijft hetzelfde)
    fft_cubes_path = os.path.join(OUTPUT_DIR, FFT_CUBES_FN)
    np.save(fft_cubes_path, all_fft_cubes)
    print(f"\n  alle FFT cubes : {all_fft_cubes.shape}  →  {fft_cubes_path}")

    # NIEUW: Sla de losse slice-0 matrix in één keer centraal op
    slice_0_path = os.path.join(OUTPUT_DIR, 'Input_slice_0_all.npy')
    np.save(slice_0_path, all_selected_slice_0.reshape(-1, NANT))
    print(f"  slice 0 output : {all_selected_slice_0.shape}  →  {slice_0_path}")

    # ─── AANPASSING 3: EENMALIG OPSLAAN NA DE LOOP ────────────────────────
    # WAAROM: Nu de loop klaar is en de matrix `all_selected_matrices` volledig gevuld is in het
    # werkgeheugen, schrijven we de complete dataset in één keer weg naar de harde schijf.
    diffusion_input_path = os.path.join(OUTPUT_DIR, 'Input_diffusie_model_training_all_uncompensated1616.npy')
    np.save(diffusion_input_path, all_selected_matrices.reshape(-1, NST, NANT))
    print(f"  diffusie input : {all_selected_matrices.shape}  →  {diffusion_input_path}")
    # ─────────────────────────────────────────────────────────────────────

    # Index voor de angle-vectors
    index_path = os.path.join(out_dir, 'first_st_angle_per_bin_index.npz')
    
    # ─── AANPASSING 4: INDEX VERWIJZING BIJWERKEN ─────────────────────────
    # WAAROM: Omdat het bestand `filenames_out` niet meer bestaat, kunnen we dat niet meer opslaan.
    # In plaats daarvan voegen we `data_file` toe met de naam van het centrale bestand. Zo weet 
    # een volgend script dat alle data in dat specifieke .npy bestand te vinden is.
    np.savez(index_path,
             tokens=np.array([str(t) for t in tokens]),
             top_bins=top_bins,
             st_index=ST_INDEX,
             data_file='Input_diffusie_model_training_all_uncompensated1616.npy',
             slice_0_file='First_slowtime_1616.npy')
    # ─────────────────────────────────────────────────────────────────────
    # Bestaande matrix voor de volledige 2D data (1616, TOP_K, 128, 64)
    all_selected_matrices = np.zeros((N, TOP_K, NST, NANT), dtype=np.complex64)


    print(f"\nKlaar. Index in {index_path}")
    


