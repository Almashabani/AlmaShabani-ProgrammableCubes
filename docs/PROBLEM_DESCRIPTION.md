# Programmable Cubes

The task is to reconfigure a connected three-dimensional assembly of typed cubes to match a target. Legal pivot commands must satisfy geometry, collision and connectivity constraints. Input specifications and four NumPy arrays per benchmark are in `problems/`. ISS: 148 cubes, 3 types, 6000 commands; JWST: 643 cubes, 6 types, 30000 commands; Enterprise: 1472 cubes, 10 types, 100000 commands. The objective combines correct typed occupancy and command count; lower normalized fitness is better.
