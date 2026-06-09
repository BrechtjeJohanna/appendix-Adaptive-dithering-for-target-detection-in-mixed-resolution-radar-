# -*- coding: utf-8 -*-
"""
Created on Wed May  6 09:32:43 2026

@author: brech
"""

# -*- coding: utf-8 -*-
import numpy as np
from pyquaternion import Quaternion
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import RadarPointCloud
from nuscenes.map_expansion.map_api import NuScenesMap
from scipy.signal import windows


# ═══════════════════════════════════════════════════════════════════════════════
# 1. INITIALISEER NUSCENES
# ═══════════════════════════════════════════════════════════════════════════════
nusc = NuScenes(version='v1.0-mini', dataroot='C:/v1.0-mini', verbose=True)
#version=naam map , dataroot=directory , verbose print info van data (voor inzicht)

# ═══════════════════════════════════════════════════════════════════════════════
# 2. RADARPARAMETERS 
# ═══════════════════════════════════════════════════════════════════════════════
fcarrier      = 76.5e9 #draaggolf van de radar (het 'nulpunt')
light_speed   = 3e8 
fadc          = 12e6 #samplefrequentie sample/s
ChirpBW       = 750e6 #verschil hoogste en laagste fz van chirp 
ChirpDuration = 28e-6 #tijd van 1 chirp
Idletime      = 5e-6 #tijd tussen 2 chirps
Schirp        = ChirpBW / ChirpDuration #chirp slope (hoe snel fz stijgt)
Tspac         = ChirpDuration + Idletime #volledige chirp periode
Lambda        = light_speed / fcarrier #golflengte bij draaggolf van 1 trilling

# ── Aanpasbare parameters ─────────────────────────────────────────────────────
radar_range = 64    #max range in meters
radar_hoek  = 60    #hoek in graden (120 in totaal)
NFT         = 64    #aantal FT/range bins
NST         = 128   #aantal ST/doppler bins
NANT        = 64    #aantal ANT/angle bins
range_res    = radar_range / NFT #meters per bin = 1m
doppler_res = (Lambda / (4 * Tspac * NST)) #m/s per bin = 0.232 
max_range    = radar_range
hoogte       = radar_range
breedte      = 2 * radar_range * np.tan(np.radians(radar_hoek)) #maakt een conische radar range vorm
canvas_size  = (NFT, NANT) #canvas grid van rangexangle

print(f"Radar range:     {radar_range}m")
print(f"Radar hoek:      ±{radar_hoek}°")
print(f"Range resolutie: {range_res:.3f}m per bin")
print(f"Doppler resolutie: {doppler_res:.3f}m per bin")
print(f"Wigvorm:         {hoogte:.1f}m × {breedte:.1f}m")
print(f"Cube shape:      ({NFT}, {NST}, {NANT})")
print(f"Masker shape:    ({NFT}, {NANT})")

# ═══════════════════════════════════════════════════════════════════════════════
# 4. CATEGORIE EN LABEL MAPPING
# ═══════════════════════════════════════════════════════════════════════════════
CATEGORY_MAP = {
    'human.pedestrian.adult':               'pedestrian',
    'human.pedestrian.child':               'pedestrian',
    'human.pedestrian.construction_worker': 'pedestrian',
    'human.pedestrian.personal_mobility':   'pedestrian',
    'human.pedestrian.police_officer':      'pedestrian',
    'human.pedestrian.stroller':            'pedestrian',
    'human.pedestrian.wheelchair':          'pedestrian',
    'vehicle.car':                          'vehicle',
    'vehicle.truck':                        'vehicle',
    'vehicle.bus.bendy':                    'vehicle',
    'vehicle.bus.rigid':                    'vehicle',
    'vehicle.trailer':                      'vehicle',
    'vehicle.construction':                 'vehicle',
    'vehicle.emergency.ambulance':          'vehicle',
    'vehicle.emergency.police':             'vehicle',
    'vehicle.motorcycle':                   'vehicle',
    'vehicle.bicycle':                      'bicycle',
    'animal':                               'animal',
}


LABEL_MAP = {
    'vehicle':    1,
    'pedestrian': 2,
    'bicycle':    3,
    'animal':     4,
}


#input: subcategorie
#return: hoofdcategorie
def get_merged_category(name): 
    return CATEGORY_MAP.get(name, None)


# ═══════════════════════════════════════════════════════════════════════════════
# 5. PIXEL CONVERSIE OP CUBE SCHAAL
# ═══════════════════════════════════════════════════════════════════════════════
#input: #x_w/y_w = coordinaten van object, ego_x/y = coordinaten auto, ego_yaw= draairichting auto
#return: px=hoeveel breedte bins, py=hoeveel lengte bins
def wereld_naar_cube_pixel(x_w, y_w, ego_x, ego_y, ego_yaw):
    """
    py → range bin  (0 = dichtbij, NFT-1 = ver weg)
    px → antenne bin (0 = links,   NANT-1 = rechts)
    """
    
    #x_w/y_w = coordinaten van object, ego_x/y = coordinaten auto, ego_yaw= draairichting auto
    dx    =  x_w - ego_x #afstand targer-auto breedte
    dy    =  y_w - ego_y #afstand target-auto lengte
    x_ego =  dx * np.cos(ego_yaw) + dy * np.sin(ego_yaw) #draait de assen van het target van wereld naar auto 
    y_ego = -dx * np.sin(ego_yaw) + dy * np.cos(ego_yaw)

    # Range → range bin
    range_m  = np.sqrt(x_ego**2 + y_ego**2) #afstand auto-object
    py       = int(range_m / range_res) #hoeveel bins het target verwijdert is

    # Hoek → antenne bin via sin(θ)
    hoek_rad = np.arctan2(y_ego, x_ego) #hoek object-auto in rad
    sin_hoek = np.sin(hoek_rad) #getal tussen -1 en 1 -> geeft verhouding terug
    px       = int((sin_hoek + 1) / 2 * NANT) #in welke breedte kolom zit het target

    return px, py



# ═══════════════════════════════════════════════════════════════════════════════
# 6. HELPERFUNCTIES CUBE
# ═══════════════════════════════════════════════════════════════════════════════
def d(k, pc):  #x^2+y^2=afstand
    return np.sqrt(pc.points[0, k]**2 + pc.points[1, k]**2)

def theta(k, pc): #hoek=tan(O/A)=y/x
    return np.arctan2(pc.points[1, k], pc.points[0, k])

def v(k, pc): #v_radiaal +1e-6 als je deelt door nul
    x, y   = pc.points[0, k], pc.points[1, k]
    vx, vy = pc.points[8, k], pc.points[9, k]
    return (vx * x + vy * y) / (d(k, pc) + 1e-6)

def rcs(k, pc):
    return pc.points[5, k]

def bouw_cube(pc):
    """Bouw radar cube voor één sample"""
    cube = np.zeros((NFT, NST, NANT), dtype=complex) #maak eerst lege cube
    for k in range(pc.nbr_points()):
        if d(k, pc) <= max_range and np.abs(pc.points[2, k]) <= 1: 
            #bouwt alleen cube als punt in range ligt
            fast_time_freq = 2*np.pi * 2*d(k,pc)*Schirp / (light_speed*fadc) 
            #f_beat= 2*d*Schirp / c, vermenigvuldigt met 2*pi om om te zetten naar rad, normaliseerd naar per sample
            slow_time_freq = 2*np.pi * 2*v(k,pc)*Tspac  / Lambda
            #verschil phase
            antenna_freq   = np.pi   * np.sin(theta(k, pc))
            #fasedraaiing per antenne
            scale_current  = (np.sqrt(np.abs(rcs(k, pc)))
                              * np.exp(1j * 2*np.pi * np.random.rand())
                              / (d(k, pc)**2 + 1e-6))
            #scale current, maakt targets ver weg en kleiner minder zichtbaar
            y_ft  = np.exp(1j * fast_time_freq * np.arange(NFT))
            y_st  = np.exp(1j * slow_time_freq * np.arange(NST))
            y_ant = np.exp(1j * antenna_freq   * np.arange(NANT))
            #maakt een complexsignaal opgebroken in stukjes van de cube
            cube += scale_current * np.einsum('i,j,k->ijk', y_ft, y_st, y_ant) 
            #maakt de cube
    return cube



def bouw_annotatie_masker(boxes_correct, ego_x, ego_y, ego_yaw):
    """
    Bouw annotatie masker op cube schaal
    shape: (NFT, NANT)
    py = range bin  (zelfde as fast-time in cube)
    px = antenne bin (zelfde as antenne in cube)
    """
    masker = np.zeros((NFT, NANT), dtype=np.uint8)
    #maak leeg masker aan

    for box in boxes_correct: #loop over alle annotaties in de scene
        merged = get_merged_category(box.name) 
        label  = LABEL_MAP.get(merged, 0)
        #krijg een categrorie -> een label terug
        
        if label == 0: #als het niet onder een van de labels valt, sla over
            continue

        dx_b    =  box.center[0] - ego_x #verschil target-auto breedte
        dy_b    =  box.center[1] - ego_y #verschil target-auto lengte
        x_ego_b =  dx_b * np.cos(ego_yaw) + dy_b * np.sin(ego_yaw) #roteren naar ego frame auto
        y_ego_b = -dx_b * np.sin(ego_yaw) + dy_b * np.cos(ego_yaw)
        r       = np.sqrt(x_ego_b**2 + y_ego_b**2) #afstand auto-target

        if r > max_range or x_ego_b < 0: #sla over als het buiten bereik is
            continue

        px, py = wereld_naar_cube_pixel(
            box.center[0], box.center[1], ego_x, ego_y, ego_yaw)
        #rekend uit in welke pixelkolom het moet staan

        # Teken cirkel op masker, maakt de breedte van een target iets groter om makkelijker van te leren 
        for ddx in range(-2, 3):
            for ddy in range(-2, 3):
                if ddx**2 + ddy**2 <= 4:
                    nx, ny = px + ddx, py + ddy
                    if 0 <= nx < NANT and 0 <= ny < NFT:
                        masker[ny, nx] = label

    return masker

# ════════════════════════════════════════════════════════════════════════════
# 7. LOOP OVER ALLE SCENES EN SAMPLES
# ════════════════════════════════════════════════════════════════════════════
alle_cubes_real = []
alle_cubes_imag = []
alle_maskers = []
alle_tokens  = []
#maakt lege arrays aan

for scene_idx, scene in enumerate(nusc.scene):
    print(f"\n═══ Scene {scene_idx+1}/{len(nusc.scene)}: {scene['name']} ═══")

    sample = nusc.get('sample', scene['first_sample_token'])
    #haalt eerste sample op

    while True:
        radar_token = sample['data']['RADAR_FRONT'] #radar token
        sd_radar    = nusc.get('sample_data', radar_token) #bestandinformatie

        # Laad point cloud
        pc = RadarPointCloud.from_file(f"C:/v1.0-mini/{sd_radar['filename']}")

        # Ego positie en draaiingen 
        pose_rec = nusc.get('ego_pose', sd_radar['ego_pose_token'])
        ego_x    = pose_rec['translation'][0]
        ego_y    = pose_rec['translation'][1]
        ego_yaw  = Quaternion(pose_rec['rotation']).yaw_pitch_roll[0]

        # Bouw radar cube
        radar_cube = bouw_cube(pc)

        # Annotaties ophalen
        boxes_correct = nusc.get_boxes(radar_token)

        # Bouw annotatie masker
        annotatie_masker = bouw_annotatie_masker(
            boxes_correct, ego_x, ego_y, ego_yaw)



        #maakt een lijst van alle cubes (im en re los), maskers en tokens
        alle_cubes_real.append(np.real(radar_cube).astype(np.float32))
        alle_cubes_imag.append(np.imag(radar_cube).astype(np.float32))
        alle_maskers.append(annotatie_masker)
        alle_tokens.append(radar_token)

        print(f"  Sample {len(alle_cubes_real):>3} — punten: {pc.nbr_points():>3} "
              f"— labels: {np.unique(annotatie_masker)}")

        if sample['next'] == '': #stopt als er geen volgende sample meer is
            break
        sample = nusc.get('sample', sample['next'])

# ═══════════════════════════════════════════════════════════════════════════════
# 8. OPSLAAN
# ═══════════════════════════════════════════════════════════════════════════════
cubes_real_array = np.array(alle_cubes_real)
cubes_imag_array = np.array(alle_cubes_imag)
maskers_array    = np.array(alle_maskers)
tokens_array     = np.array(alle_tokens)

# Combineer reëel + imaginair als één array
# shape: (N, 2, NFT, NST, NANT)
cubes_array = np.stack([cubes_real_array, cubes_imag_array], axis=1)

print(f"\n═══ Klaar ═══")
print(f"Totaal samples:   {len(alle_cubes_real)}")
print(f"Cubes shape:      {cubes_array.shape}")
print(f"  kanaal 0 = reëel")
print(f"  kanaal 1 = imaginair")
print(f"Maskers shape:    {maskers_array.shape}")
print(f"Tokens shape:     {tokens_array.shape}")
#slaat alles op
np.save('alle_cubes_LH.npy',                cubes_array)
np.save('alle_annotatie_maskers_LH.npy',    maskers_array)
np.save('alle_tokens_LH.npy',              tokens_array)

print("\nOpgeslagen als:")
print("  alle_cubes_LH.npy             ← (N, 2, NFT, NST, NANT)")
print("  alle_annotatie_maskers_LH.npy ← (N, NFT, NANT)")
print("  alle_tokens_LH.npy            ← (N,)")
