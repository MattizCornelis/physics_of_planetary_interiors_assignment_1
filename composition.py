minerals = {
    # ==========================================
    # LAYER 4: CRUST (Ambient Reference State)
    # ==========================================
    "CaO": {
        "layer": 4,
        "rho": 3340.0,      # (book) v
        "K": 112.0e9,       # (Speziale et al., 2006) v
        "alpha": 3.9e-5,    # (Fei, 1995) v
        "Cp": 934.43,       # (NIST-JANAF) v
        "k": 9.67,          # (Kingery, 1954) v
        "eta": 1e23,        # (Steinberger) v
        "rho_0": 3340.0,    # (book) v
        "T_0": 298.15,      # (book) v
        "p_0": 101325       # (book) v
    },
    "FeO_crust": {
        "layer": 4,
        "rho": 6000.0,      # (book) v
        "K": 137.8e9,       # (Shah et al., 2022) v
        "alpha": 3.73e-5,   # (Fei, 1995) v
        "Cp": 797.85,       # (NIST-JANAF) v
        "k": 3.3,           # (Akiyama, 1992) v
        "eta": 1e23,        # (Steinberger) v
        "rho_0": 6000.0,    # (book) v
        "T_0": 298.15,      # (book) v
        "p_0": 101325       # (book) v
    },
    "MgO": {
        "layer": 4,
        "rho": 3600.0,      # (book) v
        "K": 160.2e9,       # (Shah et al., 2022) v
        "alpha": 3.77e-5,   # (Fei, 1995) v
        "Cp": 1234.15,      # (NIST-JANAF) v
        "k": 55.2,          # (Hofmeister, 1999) v
        "eta": 1e23,        # (Steinberger) v
        "rho_0": 3600.0,    # (book) v
        "T_0": 298.15,      # (book) v
        "p_0": 101325       # (book) v
    },
    "Al2O3": {
        "layer": 4,
        "rho": 3980.0,      # (book) v
        "K": 253.0e9,       # (Stixrude & Lithgow-Bertelloni, 2011) v
        "alpha": 2.61e-5,   # (Fei, 1995) v
        "Cp": 1178.24,      # (NIST-JANAF) v
        "k": 7.22,          # (NIST SRD 150) v
        "eta": 1e23,        # (Steinberger) v
        "rho_0": 3980.0,    # (book) v
        "T_0": 298.15,      # (book) v
        "p_0": 101325       # (book) v
    },
    "SiO2": {
        "layer": 4,
        "rho": 2334.0,      # (book - cristobalite/tridymite polymorph) v
        "K": 37.8e9,        # (Bass, 1995) v
        "alpha": 9.19e-5,   # (Fei, 1995) v
        "Cp": 1226.67,      # (NIST-JANAF) v
        "k": 7.7,           # (Clauser & Huenges, 1995) v
        "eta": 1e23,        # (Steinberger) v
        "rho_0": 2334.0,    # (book) v
        "T_0": 298.15,      # (book) v
        "p_0": 101325       # (book) v
    },

    # ==========================================
    # LAYER 3: UPPER MANTLE (Fo90 / En90 Endmembers)
    # ==========================================
    "Olivine": {
        "layer": 3,
        "rho": 3226.79,     # (Stixrude & Lithgow-Bertelloni, 2011) v
        "K": 128.0e9,       # (Stixrude & Lithgow-Bertelloni, 2011) v
        "alpha": 4.22e-5,   # (Fei, 1995) v
        "Cp": 1696.20,      # (Berman & Brown, 1985) v
        "k": 5.2,           # (Hofmeister, 1999) v
        "eta": 1e21,        # (Steinberger) v
        "rho_0": 3226.79,   # (Stixrude & Lithgow-Bertelloni, 2011) v
        "T_0": 298.15,      # (Stixrude & Lithgow-Bertelloni, 2011) v
        "p_0": 101325       # (Stixrude & Lithgow-Bertelloni, 2011) v
    },
    "Pyroxene": {
        "layer": 3,
        "rho": 3203.10,     # (Stixrude & Lithgow-Bertelloni, 2011 - orthopyroxene En90) v
        "K": 107.0e9,       # (Stixrude & Lithgow-Bertelloni, 2011) v
        "alpha": 1.67e-5,   # (Fei, 1995) v
        "Cp": 1663.46,      # (Berman & Brown, 1985 - high-T mantle value) v
        "k": 4.5,           # (Hofmeister, 1999) v
        "eta": 1e21,        # (Steinberger) v
        "rho_0": 3203.10,   # (Stixrude & Lithgow-Bertelloni, 2011) v
        "T_0": 298.15,      # (Stixrude & Lithgow-Bertelloni, 2011) v
        "p_0": 101325       # (Stixrude & Lithgow-Bertelloni, 2011) v
    },

    # ==========================================
    # LAYER 2: LOWER MANTLE (Bridgmanite & Ferropericlase)
    # ==========================================
    "Perovskite": {
        "layer": 2,
        "rho": 4139.59,     # (Stixrude & Lithgow-Bertelloni, 2011) v
        "K": 251.0e9,       # (Stixrude & Lithgow-Bertelloni, 2011) v
        "alpha": 2.2e-5,    # (Fei, 1995) v
        "Cp": 514.56,       # (Berman & Brown, 1985 - high-T mantle value) v
        "k": 15,            # (Edmund et al., 2024) v
        "eta": 1e23,        # (Dumoulin) v
        "rho_0": 4139.59,   # (Stixrude & Lithgow-Bertelloni, 2011) v
        "T_0": 298.15,      # (Stixrude & Lithgow-Bertelloni, 2011) v
        "p_0": 101325       # (Stixrude & Lithgow-Bertelloni, 2011) v
    },
    "Wustite": {
        "layer": 2,
        "rho": 5860.03,     # (Stixrude & Lithgow-Bertelloni, 2011) v
        "K": 179.0e9,       # (Stixrude & Lithgow-Bertelloni, 2011) v
        "alpha": 1.49e-5,   # (Fei, 1995) v
        "Cp": 907.24,       # (Berman & Brown, 1985 - high-T mantle value) v
        "k": 29,            # (Hsieh et al.) v
        "eta": 1e23,        # (Dumoulin) v
        "rho_0": 5860.03,   # (Stixrude & Lithgow-Bertelloni, 2011) v
        "T_0": 298.15,      # (Stixrude & Lithgow-Bertelloni, 2011) v
        "p_0": 101325       # (Stixrude & Lithgow-Bertelloni, 2011) v
    },

    # ==========================================
    # LAYER 1: LIQUID CORE (Ambient/Liquidus EoS Reference)
    # ==========================================
    "FeS": {
        "layer": 1,
        "rho": 4900.0,      # (Shah et al., 2022) v
        "K": 135.0e9,       # (Shah et al., 2022) v
        "alpha": 6.50e-5,   # (Hauck et al., 2013 / liquid Fe-S alloy) x
        "Cp": 711.58,       # (NIST-JANAF) v
        "k": 4.0,          # (Manthilake, 2019) v
        "eta": 1e-2,        # (de Wijs et al., 1998) v
        "rho_0": 4900.0,    # (Shah et al., 2022) v
        "T_0": 298.15,      # (Shah et al., 2021 - solid EoS reference) x
        "p_0": 101325       # (Shah et al., 2021) x
    },
    "FeO_core": {
        "layer": 1,
        "rho": 5989.0,      # (Shah et al., 2022) v
        "K": 137.8e9,       # (Shah et al., 2022) v
        "alpha": 5.50e-5,   # (Komabayashi, 2014 - liquid Fe-O core component) x
        "Cp": 949.27,       # (NIST-JANAF - liquid FeO) v
        "k": 40.0,          # (Pozzo et al., 2012 - liquid Fe-O outer core)
        "eta": 1e-2,        # (de Wijs et al., 1998) v
        "rho_0": 6000.0,    # (book) v
        "T_0": 298.15,      # (book) v
        "p_0": 101325       # (book) v
    },
    "FeSi": {
        "layer": 1,
        "rho": 6543.0,      # (Shah et al., 2022) v
        "K": 230.6e9,       # (Shah et al., 2021) v
        "alpha": 6.00e-5,   # (Hauck et al., 2013 / Dumay & Cramb, 1995 - liquid Fe-Si) x
        "Cp": 835.0,        # (Pozzo et al., 2012 / NIST-JANAF liquid Fe-Si) x
        "k": 45.0,          # (Pozzo et al., 2012 / de Koker et al., 2012 - liquid Fe-Si) x
        "eta": 1e-2,        # (de Wijs et al., 1998) v
        "rho_0": 6543.0,    # (Shah et al., 2022) v
        "T_0": 298.15,      # (Shah et al., 2021) x
        "p_0": 101325       # (Shah et al., 2021) x
    },
}