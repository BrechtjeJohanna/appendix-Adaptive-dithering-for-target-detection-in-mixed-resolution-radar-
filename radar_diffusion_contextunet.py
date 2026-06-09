# -*- coding: utf-8 -*-
"""
Conditioneel Diffusiemodel voor Radar Dithering
Groep Dither — GenRadar BEP project

Gebruikt ContextUnet als backbone.

Data shapes:
    Input model:    [B, 5,   128, 64]  (kanaal 0,1 = ruizig signaal, kanaal 2,3 = anker)
    Context:        [B, 5]             (one-hot categorie)
    Output model:   [B, 5,   128, 64]  (voorspelde ruis)
    Target:         [B, 2,   128, 64]  (overige chirps reëel + imaginair)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import os
from models import ContextUnet


# DATASET KLASSE

class RadarDataset(Dataset):

    """
    Input:
        cubes:  numpy array [N, 128, 64] complex128
                N   = aantal frames
                128 = slow-time slots (chirp 1 = anker, chirps 2-128 = target)
                64  = antennes

        labels: numpy array [N] int32 
                0 = leeg
                1 = auto/voertuig
                2 = voetganger
                3 = fietser
                4 = dier

    Per sample geeft het terug:
        x:     [2, 128, 64]  float32  volledig signaal (reëel + imaginair)
        anker: [2, 128, 64]  float32  alleen eerste chirp zichtbaar, rest = 0
        c:     [5]           float32  one-hot categorie vector
    """

    def __init__(self, cubes, labels, n_classes=5):
        self.cubes     = cubes
        self.labels    = labels
        self.n_classes = n_classes
        self.max_vals = []
        for i in range(len(cubes)):
            real = cubes[i].real.astype(np.float32)
            imag = cubes[i].imag.astype(np.float32)
            data = np.stack([real, imag], axis=0)
            self.max_vals.append(np.abs(data).max() + 1e-8)
        self.max_vals = np.array(self.max_vals)


    def __len__(self):
        return len(self.cubes)

    def __getitem__(self, idx):
        bin_data = self.cubes[idx]  # [128, 64] complex128

        # Complex naar float32 — kanalen eerst
        real = bin_data.real.astype(np.float32)  # [128, 64]
        imag = bin_data.imag.astype(np.float32)  # [128, 64]
        data = np.stack([real, imag], axis=0)    # [2, 128, 64]

        # Normaliseer naar [-1, 1]
        max_val = self.max_vals[idx]
        data    = data / max_val

    
        # MTI filter om bewegende targets te isoleren 
        # De eerste chirp: shape [2, 64] -> voeg een slow-time dimensie toe -> [2, 1, 64]
        eerste_chirp = data[:, 0:1, :] 
        
        #Eerste chirp 128 keer over de slow-time as gekopieerd (axis=1) -> [2, 128, 64]
        statische_clutter = np.repeat(eerste_chirp, 128, axis=1)
        
        # Trekt de clutter af van de originele data om bewegende targets te isoleren
        mti_data = data - statische_clutter
    
        # x = het gefilterde signaal (wat het model nu moet leren genereren)
        x = mti_data.copy()  # [2, 128, 64]

        # anker = alleen eerste chirp zichtbaar, rest = 0
        anker         = np.zeros_like(data)  # [2, 128, 64]
        anker[:, 0, :] = data[:, 0, :]      # alleen chirp 1 invullen
    
        # idx loopt van 0 t/m 1615. Door te delen door 4 (en naar beneden af te ronden),
        # mappen we de indices 0,1,2,3 naar label_idx 0. Indices 4,5,6,7 naar label_idx 1, enz.
        label_idx = idx // 4  

        # one-hot categorie vector voor de context (5 klassen: leeg, auto, voetganger, fietser, dier)
        c       = np.zeros(self.n_classes, dtype=np.float32)
        c[self.labels[label_idx]] = 1.0  # [5]

        return (
            torch.from_numpy(x),     # [2, 128, 64]
            torch.from_numpy(anker), # [2, 128, 64]
            torch.from_numpy(c),     # [5]
        )

# Masker, alleen target slots meenemen in de loss
# Alleen chirps 2-128 meenemen in de loss, chirp 1 (anker) niet. Output shape: [B, 1, 128, 1]
def maak_target_masker(batch_size, device):
    mask        = torch.ones(batch_size, 1, 128, 1, device=device)
    mask[:, :, 0, :] = 0  # chirp 1 uitsluiten
    return mask


# DIFFUSIEMODEL
class DiffusionModel(nn.Module):

    def __init__(self, device=None, checkpoint_name=None):
        super(DiffusionModel, self).__init__()
        self.device          = self.initialize_device(device)
        self.file_dir        = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nuscenes")
        self.checkpoint_name = checkpoint_name
        self.nn_model        = self.initialize_nn_model(checkpoint_name, self.file_dir, self.device)
        self.create_dirs(self.file_dir)

    def train(self, cubes, labels, batch_size=8, n_epoch=20, lr=1e-3,
              timesteps=200, beta1=1e-4, beta2=0.02):
        """Traint het model op radar cube data"""
        self.nn_model.train()
        _, _, ab_t = self.get_ddpm_noise_schedule(timesteps, beta1, beta2, self.device)

        dataset    = RadarDataset(cubes, labels)
        dataloader = self.initialize_dataloader(dataset, batch_size, self.checkpoint_name, self.file_dir)
        optim      = self.initialize_optimizer(self.nn_model, lr, self.checkpoint_name, self.file_dir, self.device)
        scheduler  = self.initialize_scheduler(optim, self.checkpoint_name, self.file_dir, self.device)

        for epoch in range(self.get_start_epoch(self.checkpoint_name, self.file_dir),
                           self.get_start_epoch(self.checkpoint_name, self.file_dir) + n_epoch):
            ave_loss = 0

            for x, anker, c in tqdm(dataloader, mininterval=2, desc=f"Epoch {epoch}"):
                x     = x.to(self.device)      # [B, 2, 128, 64]
                anker = anker.to(self.device)  # [B, 2, 128, 64]
                c     = self.get_masked_context(c).to(self.device)  # [B, 4]

                # Combineer ruizig signaal + anker als 4 kanalen
                noise  = torch.randn_like(x)
                t      = torch.randint(1, timesteps + 1, (x.shape[0],)).to(self.device)
                x_pert = self.perturb_input(x, t, noise, ab_t)

                # Voeg anker toe als extra kanalen
                model_input = torch.cat([x_pert, anker], dim=1)  # [B, 4, 128, 64]

                # Voorspel ruis, pred_noise shape: [B, 4, 128, 64]
                pred_noise = self.nn_model(model_input, t / timesteps, c=c)
                # alleen eerste 2 kanalen zijn de voorspelde ruis
                pred_noise_x = pred_noise[:, :2, :, :]  # [B, 2, 128, 64]

                # Masker, alleen chirps 2-128 meenemen in loss
                mask = maak_target_masker(x.shape[0], self.device)  # [B, 1, 128, 1]

                # GECOMBINEERDE TIJD + DOPPLER (FFT) LOSS
                # 1. Standaard loss in het tijddomein 
                loss_tijd = F.mse_loss(pred_noise_x * mask, noise * mask)

                # 2. Transform van ruis en voorspelling naar Doppler-domein via 1D FFT over slow-time as (dim=1)
                # We pakken de complexe vorm [reëel + 1j * imaginair] over as 2 (de 128 chirps)
                pred_noise_complex = torch.complex(pred_noise_x[:, 0, :, :], pred_noise_x[:, 1, :, :])
                noise_complex      = torch.complex(noise[:, 0, :, :], noise[:, 1, :, :])

                # 1D FFT over de slow-time as 
                fft_pred  = torch.fft.fft(pred_noise_complex, dim=1)
                fft_noise = torch.fft.fft(noise_complex, dim=1)

                # Maskeraanpassing om ook in het FFT-domein om chirp 1 te negeren
                # .squeeze(-1) omdat de complexe matrix [B, 128, 64] is
                mask_fft = mask.squeeze(1) # Maakt er [B, 128, 1] van

                # Berekening van de loss op de amplitudes (Power Spectrum) in het Doppler-domein
                loss_doppler = F.mse_loss(torch.abs(fft_pred) * mask_fft, torch.abs(fft_noise) * mask_fft)

                # Combineer beide losses. De Doppler-loss krijgt een flinke weging  zodat het model gedwongen wordt om beweging correct te reconstrueren
                loss = loss_tijd + 1.0 * loss_doppler

                # Pas gewichten aan
                optim.zero_grad()
                loss.backward()
                optim.step()

                ave_loss += loss.item() / len(dataloader)

            scheduler.step()
            print(f"Epoch: {epoch}, loss: {ave_loss:.6f}")
            self.save_checkpoint(self.nn_model, optim, scheduler, epoch, ave_loss,
                                 timesteps, beta1, beta2, self.device,
                                 dataloader.batch_size, self.file_dir, None)

    @torch.no_grad()
    def sample_ddpm(self, n_samples, anker, c, timesteps=None, beta1=None, beta2=None):
        """
        Genereert het dithersignaal via het reverse diffusieproces.

        anker: [n_samples, 2, 128, 64]  eerste chirp (rest = 0)
        c:     [n_samples, 4]           one-hot categorie

        Returns: [n_samples, 2, 128, 64] float32
        """
        if all([timesteps, beta1, beta2]):
            a_t, b_t, ab_t = self.get_ddpm_noise_schedule(timesteps, beta1, beta2, self.device)
        else:
            timesteps, a_t, b_t, ab_t = self.get_ddpm_params_from_checkpoint(
                self.file_dir, self.checkpoint_name, self.device)

        self.nn_model.eval()

        # Start met pure ruis
        samples = torch.randn(n_samples, 2, 128, 64, device=self.device)

        # Reverse proces
        for t in range(timesteps, 0, -1):
            if t % 50 == 0:
                print(f"Sampling timestep {t}")

            z = torch.randn_like(samples) if t > 1 else 0

            # Combineren van ruizig signaal + anker
            model_input = torch.cat([samples, anker], dim=1)  # [B, 4, 128, 64]

            pred_noise_full = self.nn_model(
                model_input,
                torch.tensor([t / timesteps], device=self.device).expand(n_samples),
                c=c,
            )
            pred_noise = pred_noise_full[:, :2, :, :]  # [B, 2, 128, 64]

            samples = self.denoise_add_noise(samples, t, pred_noise, a_t, b_t, ab_t, z)

            # Chirp 1 wordt altijd terug gezet naar het anker
            samples[:, :, 0, :] = anker[:, :, 0, :]

        return samples

    def perturb_input(self, x, t, noise, ab_t):
        """Voegt ruis toe aan x op tijdstap t"""
        return (ab_t.sqrt()[t, None, None, None] * x +
                (1 - ab_t[t, None, None, None]).sqrt() * noise)

    def get_ddpm_noise_schedule(self, timesteps, beta1, beta2, device):
        """Berekent ruisschema variabelen"""
        b_t  = torch.linspace(beta1, beta2, timesteps + 1, device=device)
        a_t  = 1 - b_t
        ab_t = torch.cumprod(a_t, dim=0)
        return a_t, b_t, ab_t

    def get_ddpm_params_from_checkpoint(self, file_dir, checkpoint_name, device):
        """Laadt ruisschema uit checkpoint"""
        checkpoint = torch.load(
            os.path.join(file_dir, "checkpoints", checkpoint_name),
            torch.device("cpu")
        )
        T = checkpoint["timesteps"]
        a_t, b_t, ab_t = self.get_ddpm_noise_schedule(
            T, checkpoint["beta1"], checkpoint["beta2"], device
        )
        return T, a_t, b_t, ab_t

    def denoise_add_noise(self, x, t, pred_noise, a_t, b_t, ab_t, z):
        """Verwijdert voorspelde ruis en voegt kleine nieuwe ruis toe"""
        noise    = b_t.sqrt()[t] * z
        denoised = (x - pred_noise * ((1 - a_t[t]) / (1 - ab_t[t]).sqrt())) / a_t[t].sqrt()
        return denoised + noise

    def get_masked_context(self, context, p=0.9):
        """Maskeert willekeurig de context (classifier-free guidance)"""
        mask = torch.bernoulli(torch.ones(context.shape[0], 1) * p)
        return context * mask

    def initialize_nn_model(self, checkpoint_name, file_dir, device):
        """Maakt ContextUnet aan"""
        nn_model = ContextUnet(
            in_channels = 4,    # 2 kanalen signaal + 2 kanalen anker
            height      = 128,  # slow-time slots
            width       = 64,   # antennes
            n_feat      = 64,   # aantal features
            n_cfeat     = 5,    # one-hot categorie (leeg/auto/fiets/voetganger/dier)
            n_downs     = 2,    # aantal downsampling stappen
        )
        if checkpoint_name:
            checkpoint = torch.load(
                os.path.join(file_dir, "checkpoints", checkpoint_name),
                map_location=device
            )
            nn_model.load_state_dict(checkpoint["model_state_dict"])
        return nn_model.to(device)

    def save_checkpoint(self, model, optimizer, scheduler, epoch, loss,
                        timesteps, beta1, beta2, device, batch_size, file_dir, save_dir):
        """Slaat checkpoint op"""
        folder = file_dir if save_dir is None else save_dir
        fpath  = os.path.join(folder, "checkpoints", f"radar_dither_checkpoint_{epoch}.pth")
        torch.save({
            "epoch":                epoch,
            "model_state_dict":     model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "loss":                 loss,
            "timesteps":            timesteps,
            "beta1":                beta1,
            "beta2":                beta2,
            "device":               device,
            "batch_size":           batch_size,
        }, fpath)

    def create_dirs(self, file_dir):
        """Maakt benodigde mappen aan"""
        for dir_name in ["checkpoints", "results"]:
            os.makedirs(os.path.join(file_dir, dir_name), exist_ok=True)

    def initialize_optimizer(self, nn_model, lr, checkpoint_name, file_dir, device):
        """Maakt optimizer aan"""
        optim = torch.optim.Adam(nn_model.parameters(), lr=lr)
        if checkpoint_name:
            checkpoint = torch.load(
                os.path.join(file_dir, "checkpoints", checkpoint_name),
                map_location=device
            )
            optim.load_state_dict(checkpoint["optimizer_state_dict"])
        return optim

    def initialize_scheduler(self, optimizer, checkpoint_name, file_dir, device):
        """Maakt scheduler aan"""
        scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1, end_factor=0.01, total_iters=50
        )
        if checkpoint_name:
            checkpoint = torch.load(
                os.path.join(file_dir, "checkpoints", checkpoint_name),
                map_location=device
            )
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        return scheduler

    def get_start_epoch(self, checkpoint_name, file_dir):
        """Geeft startepoch terug"""
        if checkpoint_name:
            return torch.load(
                os.path.join(file_dir, "checkpoints", checkpoint_name),
                map_location=torch.device("cpu")
            )["epoch"] + 1
        return 0

    def initialize_dataloader(self, dataset, batch_size, checkpoint_name, file_dir):
        """Maakt dataloader aan"""
        if checkpoint_name:
            batch_size = torch.load(
                os.path.join(file_dir, "checkpoints", checkpoint_name),
                map_location=torch.device("cpu")
            )["batch_size"]
        return DataLoader(dataset, batch_size, shuffle=True)

    def initialize_device(self, device):
        """Kiest beste beschikbare hardware"""
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        return torch.device(device)


# MAIN
if __name__ == "__main__":
    # Zet TRAINEN_NODIG op False als je alleen een voorspelling wilt doen.
    # Vul bij CHECKPOINT de naam in van je bestand uit de 'checkpoints' map.
    TRAINEN_NODIG = False
    CHECKPOINT    = "radar_dither_checkpoint_59.pth" 

    # 2. DATA LADEN
    cubes_bin  = np.load("C:/Users/lizeh/Downloads/nuscenes/Input_diffusie_model_training_all_uncompensated1616.npy", mmap_mode='r')
    labels = np.load("C:/Users/lizeh/Downloads/nuscenes/alle_annotatie_maskers_LH.npy")
    
    # 3. MODEL INITIALISEREN
    # Als TRAINEN_NODIG op False staat, laadt hij hier de gewichten van je checkpoint
    model_checkpoint = None if TRAINEN_NODIG else (CHECKPOINT if CHECKPOINT else None)
    
    model = DiffusionModel(checkpoint_name=model_checkpoint)
    
    if TRAINEN_NODIG:
        print("Start training op de volledige dataset...")
        model.train(
            cubes      = cubes_bin,
            labels     = labels,
            batch_size = 8,
            n_epoch    = 60,
            lr         = 1e-3,
            timesteps  = 200,
        )

        print("\nTraining klaar. Genereer dithersignalen...")
        dataset = RadarDataset(cubes_bin, labels)

        AANTAL_TE_GENEREREN = 8
        alle_dithers = []   

        output_folder = os.path.join(model.file_dir, "results")
        os.makedirs(output_folder, exist_ok=True)

        for idx in range(min(AANTAL_TE_GENEREREN, len(dataset))):
            x, anker, c = dataset[idx]
            anker = anker.unsqueeze(0).to(model.device)
            c     = c.unsqueeze(0).to(model.device)

            dither_float = model.sample_ddpm(
                n_samples = 1,
                anker     = anker,
                c         = c,
                timesteps = 200,
                beta1     = 1e-4,
                beta2     = 0.02,
            )

            # Terugschalen naar originele range
            max_val      = dataset.max_vals[idx]
            dither_float = dither_float * max_val

            # Omzetten naar complex voor andere groep
            dither = (dither_float[0, 0].cpu().numpy() +
                      1j * dither_float[0, 1].cpu().numpy())

            alle_dithers.append(dither)
            print(f"Matrix index {idx} (Frame {idx // 4}, Bin {idx % 4}) gegenereerd.")

        verzamel_pad = os.path.join(output_folder, "gegenereerde_dithers_selectie.npy")
        np.save(verzamel_pad, np.array(alle_dithers))
        
        print(f"\nKlaar! Bestanden opgeslagen in: {verzamel_pad}")

    else:
        #voorspellen zonder trainingsloop
        print(f"\nModus: Voorspellen met gewichten uit {CHECKPOINT}")
        
        # Stel je wilt van FRAME 10 de 4 rangebins voorspellen:
        FRAME_NR = 400  # Frame 400 betekent in de grote matrix indices: 1600, 1601, 1602, 1603
        dataset  = RadarDataset(cubes_bin, labels)
        frame_dithers = []
        start_idx = FRAME_NR * 4
        
        print(f"Genereer 4 rangebins voor Frame {FRAME_NR}...")
        for i in range(4):
            current_idx = start_idx + i
            _, anker, c = dataset[current_idx]

            # Genereer de voorspelling via het model
            dither_float = model.sample_ddpm(
                n_samples = 1,
                anker     = anker.unsqueeze(0).to(model.device),
                c         = c.unsqueeze(0).to(model.device),
                timesteps = 200,
            )

            # Terugschaal-factor toepassen
            max_val = dataset.max_vals[current_idx]
            dither_np = dither_float[0].cpu().numpy() * max_val

            
            #DE CLUTTER WEER TERUGOPTELLEN NA HET MODEL
            #De eerste chirp uit het anker wordt gepakt (die bevat de originele waarden * max_val)
            anker_np = anker.numpy() * max_val
            eerste_chirp = anker_np[:, 0:1, :]  # Shape [2, 1, 64]
            
            #128x64 statische matrix (net zoals in de dataset)
            statische_clutter = np.repeat(eerste_chirp, 128, axis=1) # Shape [2, 128, 64]
            
            # De clutter weer terug optellen bij de voorspelling van het model
            dither_hersteld_np = dither_np + statische_clutter
            
            # Omzetten naar complexe matrix [128, 64] voor de FFT-visualisatie
            dither_complex = dither_hersteld_np[0] + 1j * dither_hersteld_np[1]
            frame_dithers.append(dither_complex)
            
            print(f" -> Bin {i} (Matrix index {current_idx}) klaar.")

        # Zet de 4 matrices om naar één numpy array van shape [4, 128, 64]
        frame_dithers_np = np.array(frame_dithers)

        script_map = os.path.dirname(os.path.abspath(__file__))
        bestandsnaam = f"voorspelling_frame_{FRAME_NR}_4bins.npy"
        volledig_pad = os.path.join(script_map, bestandsnaam)
        
        # Opslaan
        np.save(volledig_pad, frame_dithers_np)
        print(f"\nSuccesvol opgeslagen! Shape: {frame_dithers_np.shape}")
        print(f"Locatie van het bestand: {volledig_pad}")
        
