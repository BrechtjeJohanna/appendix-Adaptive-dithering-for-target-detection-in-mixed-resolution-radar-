import os
import numpy as np

# ─── Config ──────────────────────────────────────────────────────────────
INPUT_DIR    = '/Users/juliagoedhart/Downloads'
OUTPUT_DIR   = '/Users/juliagoedhart/Downloads'
RAW_CUBES_FN = 'alle_cubes_LH.npy'
TOKENS_FN    = 'alle_tokens_LH.npy'
OUT_SUBDIR   = 'first_st_angle_per_bin3'  # Map waarin alle losse bestanden komen, heb ik nu aangepast naar 'first_st_angle_per_bin3' zodat je de oude map met de 2D FFT bestanden nog hebt staan voor het geval dat je die later nog nodig hebt.

NFT, NST, NANT      = 64, 128, 64 #(fast-time, slow-time, antenna)
EXPECTED_CUBE_SHAPE = (NFT, NST, NANT)
TOP_K               = 4  # Rank 0 t/m Rank 3, we nemen dus 4 range bins per cube met de hoogste energie

# Assen voor de 3D FFT, want om de energie te bepalen doen we FFT over alles
AX_FT, AX_ST, AX_ANT = 0, 1, 2


def fft_cube_3d_shifted(cube_complex):
    """Voert een volledige 3D FFT uit. Normaliseert unitair en
       shiften van Doppler en Angle naar het midden."""
    out = np.fft.fftn(cube_complex, axes=(AX_FT, AX_ST, AX_ANT)) # np.fft.fftn betekent dus een n-dimensionale FFT
    out = np.fft.fftshift(out, axes=(AX_ST, AX_ANT)) # zorgt dat het 0 punt ook in het midden komt te staan (makkelijker af te lezen)
    return out


if __name__ == "__main__": # zorgt dat de code alleen uitgevoerd wordt als je dit script direct runt, en niet als je het importeert in een andere script
    print("Laden van inputs…")
    raw_cubes = np.load(os.path.join(INPUT_DIR, RAW_CUBES_FN), mmap_mode='r')
    tokens    = np.load(os.path.join(INPUT_DIR, TOKENS_FN))

    N = raw_cubes.shape[0] # leest hoeveel cubes er in totaal zijn, dat is dus het aantal samples (N)
    print(f"  Aantal samples (N): {N}")

    # Maak de bestemmingsmap aan
    out_dir = os.path.join(OUTPUT_DIR, OUT_SUBDIR)
    os.makedirs(out_dir, exist_ok=True)

    # Matrices/lijsten voor de administratie
    chosen_top_bins = np.zeros((N, TOP_K), dtype=np.int32) # en omdat we 4 range bins per cube opslaan, verwacht je (404,4)
    filenames_out   = []

    print("\nStarten met 3D FFT en het uitschrijven van losse bestanden…")
    
    for i in range(N):
        token = str(tokens[i])

        # 1. 3D FFT berekenen
        cube = np.asarray(raw_cubes[i], dtype=np.complex64)
        fft_cube = fft_cube_3d_shifted(cube) # roept de eerder gedefinieerde functie aan die de 3D FFT uitvoert en shiftt naar het midden

        # 2. Energie berekenen en top-4 bins bepalen
        energie_per_bin = np.sum(np.abs(fft_cube) ** 2, axis=(AX_ST, AX_ANT)) # maakr niet uit hoe je die energie berekent, je vergelijkt namelijk alleen welke bin groter is dan de andere
        top_k_bins = np.argsort(energie_per_bin)[::-1][:TOP_K] # sorteert de energie van hoog naar laag en pakt de 4 indices omdat TOP_K=4 is, dus de 4 bins met de hoogste energie
        chosen_top_bins[i, :] = top_k_bins #slaat de top_k_bins op in rij i van de matrix

        # 3. Exporteer elke rank als een los .npy bestand 
        per_sample_files = []
        for r in range(TOP_K):
            rb = top_k_bins[r]
            
            # We pakken de 2D Doppler-Angle matrix van die specifieke range bin -> (128, 64)
            doppler_angle_matrix = fft_cube[rb, :, :]
            
            # Bestandsnaam bouwen 
            fname = f"{token}_rank{r}_bin{rb}.npy"
            # fname = f"sample{i:04d}_{token}_rank{r}_bin{rb}.npy" #alleen voor als je ook erbij wil zetten welk sample nummer het is, maar dat is misschien overbodig omdat je token al uniek is
            full_save_path = os.path.join(out_dir, fname)
            
            # Sla de matrix op
            np.save(full_save_path, doppler_angle_matrix.astype(np.complex64))
            per_sample_files.append(fname)

        filenames_out.append(per_sample_files)

        # alleen voor de print statement tijdens het runnen, zodat je een idee hebt van de voortgang
        if (i + 1) % 10 == 0 or i == N - 1:
            print(f"  [{i+1:>4d}/{N}] {token} opgesplitst in {TOP_K} bestanden.")

    # ─── INDEXBESTAND EMMAKEN ──────────────────────────────────────────────
    index_path = os.path.join(out_dir, 'top_bins_index.npz')
    np.savez(index_path,
             tokens=np.array([str(t) for t in tokens]),
             top_bins=chosen_top_bins,
             filenames=np.array(filenames_out))
    
    print(f"Klaar! De map '{OUT_SUBDIR}' staat nu vol met losse bestanden.")
    print(f"Index opgeslagen in: {index_path}")