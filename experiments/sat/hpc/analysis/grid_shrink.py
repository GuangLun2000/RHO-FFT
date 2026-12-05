import grid
pairs = [
    ("t3 mean", "tune-t3-revised", ["hpc4", "hpc7"]), ("t3 shrink", "tune-t3-revised_shrink", ["hpc24"]),
    ("t3 hr mean", "tune-t3-revised-hr", ["hpc4"]), ("t3 hr shrink", "tune-t3-revised_shrink-hr", ["hpc24"]),
    ("t2 mean", "tune-t2-revised", ["hpc2"]), ("t2 shrink", "tune-t2-revised_shrink", ["hpc24"]),
    ("t2 hr mean", "tune-t2-revised-hr", ["hpc2"]), ("t2 hr shrink", "tune-t2-revised_shrink-hr", ["hpc24"]),
    ("t1 mean", "tune-t1-revised", ["hpc2", "hpc7"]), ("t1 shrink", "tune-t1-revised_shrink", ["hpc24"]),
    ("t3 pib0.1 mean", "tune-t3-revised-pib0.1", ["hpc13"]), ("t3 pib0.1 shrink", "tune-t3-revised_shrink-pib0.1", ["hpc24"]),
    ("t3 pib0.05 mean", "tune-t3-revised-pib0.05", ["hpc13"]), ("t3 pib0.05 shrink", "tune-t3-revised_shrink-pib0.05", ["hpc24"]),
    ("t2 pib0.1 mean", "tune-t2-revised-pib0.1", ["hpc19"]), ("t2 pib0.1 shrink", "tune-t2-revised_shrink-pib0.1", ["hpc24"]),
    ("t2 pib0.05 mean", "tune-t2-revised-pib0.05", ["hpc19"]), ("t2 pib0.05 shrink", "tune-t2-revised_shrink-pib0.05", ["hpc24"]),
    ("t3 hr ground HO-FL", "tune-t3-ground-hr", ["hpc12", "hpc11"]), ("t3 hr ground mean", "tune-t3-ground_revised-hr", ["hpc19"]),
    ("t3 hr ground shrink", "tune-t3-ground_shrink-hr", ["hpc24"]),
    ("t3 hr 3gs HO-FL", "tune-t3-ground-3gs-hr", ["hpc12", "hpc11"]), ("t3 hr 3gs mean", "tune-t3-ground_revised-3gs-hr", ["hpc19"]),
    ("t3 hr 3gs shrink", "tune-t3-ground_shrink-3gs-hr", ["hpc24"]),
]
print(" " * 31 + "  ".join(f"{s:^8}" for s in grid.STEPS))
for name, prefix, sessions in pairs:
    grid.show(name, grid.grid(prefix, sessions))
