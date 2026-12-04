import numpy as np


"""For the partice it is assumed that the biot number is very small."""


sigma_s = 5.670374419*10**(-8)

# Titanium phase-change data. Tm, Tb and Hb: Lange's Handbook of Chemistry, 15th ed.
# (Dean 1999). Hm: NIST-JANAF Ti-001 (14.15 kJ/mol; JANAF puts the melting point at 1939 K).
Tmp = 1668 + 273.15

Tbp = 3287 + 273.15   # Ti normal boiling point, 3560 K (was 3260 C = 3533 K)

Hm = 14.15 * 1000 / 47.867 * 1000  # J/
Hb = 425 * 1000 / 47.867 * 1000  # J/

