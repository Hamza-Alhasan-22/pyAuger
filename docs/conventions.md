# Conventions

This page states what pyAuger calculates, so that its results can be compared with other codes and papers.

## Auger coefficient

$$C_n = \frac{4\pi}{\hbar}\,\frac{1}{n^2 p}\,\frac{1}{V} \sum_{\mathbf{1},\mathbf{3},\mathbf{4}} w_1 w_3 w_4\, P\, |M|^2\, \delta(E_1 + E_3 - E_2 - E_4)$$

$$C_p = \frac{4\pi}{\hbar}\,\frac{1}{p^2 n}\,\frac{1}{V} \sum_{\mathbf{1},\mathbf{2},\mathbf{3}} w_1 w_2 w_3\, P\, |M|^2\, \delta(E_2 + E_3 - E_1 - E_4)$$

Each index stands for a band and a k-point, *w* are the k-point weights (they add up to 1), *V* is the unit-cell volume, *n* and *p* are the carrier densities including both spins, and *P* is the product of the four occupation factors.

| Type | State 1 | State 2 | State 3 | State 4 |
|------|---------|---------|---------|---------|
| eeh | electron | high-energy empty CB state | electron | hole |
| ehh | electron | hole | hole | high-energy filled VB state |

The coefficient describes the forward (recombination) process, divided by n²p or p²n. The reverse process is not subtracted, so the coefficient is meant for carrier densities well above the intrinsic density.

## Matrix element

$$|M|^2 = |M_d|^2 + |M_x|^2 + |M_d - M_x|^2$$

This sum already contains the spin sum.

## Umklapp

The fourth k-point is folded into the first Brillouin zone, where its wavefunction is stored. pyAuger reads the four k-points from the WAVECAR and calculates the reciprocal-lattice vector between them:

| Type | Δ |
|------|---|
| eeh | k₁ + k₃ − k₂ − k₄ |
| ehh | k₂ + k₃ − k₁ − k₄ |

With the overlap integrals $I_{ab}(\mathbf{G}) = \sum_{\mathbf{G}_1} c_a^*(\mathbf{G}_1)\, c_b(\mathbf{G}_1 - \mathbf{G})$, the direct term for eeh is

$$M_d = \frac{e^2}{\varepsilon_0 V} \sum_{\mathbf{G}} I_{34}(\mathbf{G})\, I_{12}(-\Delta - \mathbf{G})\, \frac{1}{\varepsilon(q)\,(q^2 + \lambda^2)}, \qquad \mathbf{q} = \mathbf{k}_3 - \mathbf{k}_4 + \mathbf{G}$$

The exchange term follows by exchanging states 2 and 4.

## Screening

The dielectric function is the model of Cappellini et al. ([PRB 47, 9892 (1993)](https://doi.org/10.1103/PhysRevB.47.9892)) in the form used by Kioupakis et al.:

$$\varepsilon(q) = 1 + \left[ (\varepsilon_\infty - 1)^{-1} + \alpha \left(\frac{q}{q_{TF}}\right)^2 + \frac{\hbar^2 q^4}{4 m^2 \omega_p^2} \right]^{-1}, \qquad \alpha = 1.563$$

With a dielectric tensor, ε∞ is replaced by its value along the direction of **q**.

λ is the inverse screening length of the free carriers. Electrons and holes contribute separately. The Debye expression is used for a carrier type that is not degenerate, and the Thomas–Fermi expression when its quasi-Fermi level lies more than 1.5 k_BT inside the band.
