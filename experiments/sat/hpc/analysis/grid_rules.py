import grid
pairs = [
    ("t3 mean", "tune-t3-revised", ["hpc4", "hpc7"]), ("t3 shrink", "tune-t3-revised_shrink", ["hpc24"]), ("t3 all", "tune-t3-revised_all", ["hpc26"]),
    ("t3 hr mean", "tune-t3-revised-hr", ["hpc4"]), ("t3 hr shrink", "tune-t3-revised_shrink-hr", ["hpc24"]), ("t3 hr all", "tune-t3-revised_all-hr", ["hpc26"]),
    ("t2 mean", "tune-t2-revised", ["hpc2"]), ("t2 shrink", "tune-t2-revised_shrink", ["hpc24"]), ("t2 all", "tune-t2-revised_all", ["hpc26"]),
    ("t2 hr mean", "tune-t2-revised-hr", ["hpc2"]), ("t2 hr shrink", "tune-t2-revised_shrink-hr", ["hpc24"]), ("t2 hr all", "tune-t2-revised_all-hr", ["hpc26"]),
    ("t1 mean", "tune-t1-revised", ["hpc2", "hpc7"]), ("t1 shrink", "tune-t1-revised_shrink", ["hpc24"]), ("t1 all", "tune-t1-revised_all", ["hpc26"]),
    ("t3 pib0.1 mean", "tune-t3-revised-pib0.1", ["hpc13"]), ("t3 pib0.1 shrink", "tune-t3-revised_shrink-pib0.1", ["hpc24"]), ("t3 pib0.1 all", "tune-t3-revised_all-pib0.1", ["hpc26"]),
    ("t3 pib0.05 mean", "tune-t3-revised-pib0.05", ["hpc13"]), ("t3 pib0.05 shrink", "tune-t3-revised_shrink-pib0.05", ["hpc24"]), ("t3 pib0.05 all", "tune-t3-revised_all-pib0.05", ["hpc26"]),
    ("t2 pib0.1 mean", "tune-t2-revised-pib0.1", ["hpc19"]), ("t2 pib0.1 shrink", "tune-t2-revised_shrink-pib0.1", ["hpc24"]), ("t2 pib0.1 all", "tune-t2-revised_all-pib0.1", ["hpc26"]),
    ("t2 pib0.05 mean", "tune-t2-revised-pib0.05", ["hpc19"]), ("t2 pib0.05 shrink", "tune-t2-revised_shrink-pib0.05", ["hpc24"]), ("t2 pib0.05 all", "tune-t2-revised_all-pib0.05", ["hpc26"]),
    ("ground HO-FL", "tune-t3-ground-hr", ["hpc12", "hpc11"]), ("ground mean", "tune-t3-ground_revised-hr", ["hpc19"]),
    ("ground shrink", "tune-t3-ground_shrink-hr", ["hpc24"]), ("ground all+search", "tune-t3-ground_line-hr", ["hpc26"]),
    ("3gs HO-FL", "tune-t3-ground-3gs-hr", ["hpc12", "hpc11"]), ("3gs mean", "tune-t3-ground_revised-3gs-hr", ["hpc19"]),
    ("3gs shrink", "tune-t3-ground_shrink-3gs-hr", ["hpc24"]), ("3gs all+search", "tune-t3-ground_line-3gs-hr", ["hpc26"]),
]
print(" " * 31 + "  ".join(f"{s:^8}" for s in grid.STEPS))
for name, prefix, sessions in pairs:
    grid.show(name, grid.grid(prefix, sessions))
