# ── Shared Configuration for Mars Terrain Project ──

IMG_SIZE = 224

MODEL_PATH = "mars_terrain_model.keras"

BEST_MODEL_PATH = "best_model.keras"

CLASSES = [
    'bright dune',
    'crater',
    'dark dune',
    'impact ejecta',
    'slope streak',
    'spider',
    'swiss cheese'
]

TERRAIN_RISK = {
    'crater': "Danger",
    'impact ejecta': "Very Dangerous",
    'spider': "Danger",
    'dark dune': "Moderate Risk",
    'bright dune': "Moderate Risk",
    'slope streak': "Low Risk",
    'swiss cheese': "Unknown"
}

# Numerical risk scores (0 = safe, 100 = extremely dangerous)
TERRAIN_RISK_SCORE = {
    'bright dune': 40,
    'crater': 75,
    'dark dune': 45,
    'impact ejecta': 90,
    'slope streak': 20,
    'spider': 80,
    'swiss cheese': 70
}

TERRAIN_INFO = {
    'bright dune': {
        'description': "Bright dunes are extensive deposits of fine-grained, light-colored sand "
                       "formed by persistent Martian wind activity. These dunes often display "
                       "well-defined ripple patterns, ridges, and crescent-shaped (barchan) "
                       "structures, indicating active sediment movement. The sand is loosely "
                       "packed and highly mobile.",
        'risk_reason': "The loose and unconsolidated sand significantly reduces wheel traction, "
                       "leading to slippage and sinkage. Rovers may struggle to maintain forward "
                       "movement, especially on slopes or dune crests, increasing the risk of "
                       "getting partially stuck.",
        'formation': "Aeolian (wind-driven) processes involving erosion, transport, and deposition "
                     "of fine particles over long periods."
    },

    'crater': {
        'description': "Craters are circular depressions formed by high-velocity impacts from "
                       "asteroids or meteorites. They often include raised rims, steep inner walls, "
                       "central peaks, and layered deposits. Over time, craters may undergo erosion "
                       "and partial filling, creating complex terrain inside.",
        'risk_reason': "Steep slopes, unstable edges, and loose material increase the risk of rover "
                       "sliding, tipping, or becoming trapped. Deep craters can also limit "
                       "communication and visibility.",
        'formation': "Hypervelocity impacts followed by excavation, shock compression, and "
                     "gravitational collapse."
    },

    'dark dune': {
        'description': "Dark dunes are composed of basaltic, mineral-rich sand derived from volcanic "
                       "rocks. Their dark color comes from iron- and magnesium-rich minerals. These "
                       "dunes are often found in low-lying areas such as crater floors and may show "
                       "signs of active movement.",
        'risk_reason': "The fine and often deeper sand increases the likelihood of wheel sinkage and "
                       "loss of traction. Hidden soft layers beneath the surface can make navigation "
                       "unpredictable and risky.",
        'formation': "Weathering of volcanic basalt followed by wind-driven transport and deposition."
    },

    'impact ejecta': {
        'description': "Impact ejecta consists of rocks, dust, and debris scattered around a crater "
                       "after an impact event. The terrain is highly irregular, with a mix of large "
                       "boulders, sharp rocks, and uneven surfaces.",
        'risk_reason': "Sharp rocks can damage rover wheels, while uneven terrain can strain the "
                       "suspension system. Sudden elevation changes make navigation difficult and "
                       "increase the risk of mechanical failure.",
        'formation': "Material is ejected outward during an impact and deposited around the crater."
    },

    'slope streak': {
        'description': "Slope streaks are narrow, elongated markings found on steep slopes, formed "
                       "by dust avalanches or dry granular flows. They typically start from a point "
                       "source and extend downhill, gradually fading over time.",
        'risk_reason': "These areas indicate loose surface material on slopes, which can reduce "
                       "traction and cause minor slippage. However, with careful navigation, they "
                       "are generally traversable.",
        'formation': "Gravity-driven movement of dust and fine particles down steep slopes."
    },

    'spider': {
        'description': "Spider terrain (araneiforms) consists of radial channel patterns found "
                       "primarily near the Martian south pole. These patterns form beneath seasonal "
                       "carbon dioxide ice layers, where trapped gas builds pressure and escapes, "
                       "carving branching channels into the ground.",
        'risk_reason': "Subsurface voids and fragile surface structures create a high risk of ground "
                       "collapse under rover weight. The irregular channels also obstruct movement "
                       "and can damage rover systems.",
        'formation': "Seasonal sublimation of carbon dioxide ice generates pressurized gas that "
                     "erupts and erodes the surface."
    },

    'swiss cheese': {
        'description': "Swiss cheese terrain consists of circular or elliptical pits in the Martian "
                       "south polar carbon dioxide ice cap. These pits have steep walls and flat "
                       "floors and gradually expand as the ice sublimates.",
        'risk_reason': "The surface is highly unstable due to ongoing sublimation. Hidden cavities "
                       "and thin ice layers may collapse unexpectedly, posing a serious hazard to "
                       "rovers.",
        'formation': "Differential sublimation of carbon dioxide ice driven by seasonal temperature "
                     "changes and solar radiation."
    }
}
