# Kernel builder

Choose an envelope, a visibility function and a latitude distribution, set
their parameters, and watch a simulated star and its light curve respond. The
kernel and power-spectrum views show the GP kernel those choices define, and the
code under the figure builds the same kernel with `spotgp`, ready to copy into a
script or notebook.

```{raw} html
<iframe id="spotgp-builder" src="_static/builder/index.html" title="spotgp kernel builder"
        style="width:100%;height:2600px;border:0;display:block" loading="lazy"></iframe>
<script>
  window.addEventListener("message", function (e) {
    var h = e.data && e.data.spotgpBuilderHeight;
    if (h) document.getElementById("spotgp-builder").style.height = h + "px";
  });
</script>
<p><a href="_static/builder/index.html" target="_blank" rel="noopener">Open the builder on a page of its own</a></p>
```

## What the page computes

The page runs a JavaScript port of the pieces of `spotgp` it shows, so it needs
no server:

- **Envelope.** Each class's flux profile $g(t)$, the function whose
  autocorrelation `R_Gamma` returns, is sampled on 8192 points, and
  $R_\Gamma(\tau)$ is its FFT autocorrelation. The preview under the menu plots
  $g(t)$. For the single trapezoids $g$ is the square of the radius trapezoid
  that their `Gamma()` returns.
- **Visibility.** $|c_n(I,\Phi)|^2$ come from a 512-point DFT of the visibility
  over one rotation, as in `spotgp`'s numerical visibility classes.
- **Latitudes.** The kernel averages over 64 Gauss–Legendre latitudes in each
  piece of the support of $p(\Phi)$. The two butterfly distributions are mirrored
  in both hemispheres: *Butterfly lobes* puts Gaussians of width $\sigma$ at
  $\pm\Phi_0$, and *Butterfly cycle* averages a Gaussian belt of width $\sigma$
  drifting at a constant rate from the start latitude to the end latitude,
  $p(\Phi) \propto \sum_\pm [\mathrm{erf}((\pm\Phi - \Phi_\mathrm{lo})/\sqrt{2}\sigma) - \mathrm{erf}((\pm\Phi - \Phi_\mathrm{hi})/\sqrt{2}\sigma)]$.
- **Kernel.**
  $K(\tau) = \sigma_k^2 R_\Gamma(\tau) \sum_n h_n \langle |c_n|^2 \cos[n\,\omega(\Phi)\,\tau] \rangle_\Phi$,
  with $h_0 = 1$, $h_{n \geq 1} = 2$, $\omega(\Phi) = 2\pi(1 - \kappa \sin^2\Phi)/P_\mathrm{eq}$
  and $\sigma_k = \sqrt{\dot N}\,(1 - f_\mathrm{spot})\,\alpha_\mathrm{max}^2$.
  The power spectrum is its Fourier transform.
- **Light curve.** Spots emerge as a Poisson process at the chosen rate, at
  latitudes drawn from $p(\Phi)$ and random longitudes. Spot $k$ removes
  $(1 - f_\mathrm{spot})\,\alpha_\mathrm{max}^2\, g(t - t_k)\, \mathcal{V}(\mu_k(t))$
  from the flux.

`tests/test_docs_builder.py` checks that every class and argument in the menus
exists in `spotgp`, runs the generated code for every class, and compares the
page's kernel with `AnalyticKernel`, to a few parts in $10^4$ of $K(0)$.

`spotgp` has no butterfly class, so for those two the code defines one on
`LatitudeDistributionFunction` (with the default `lat_range` of $\pm 90^\circ$
and no free parameters), and `AnalyticKernel` integrates it on the same latitude
nodes as the page. `LightcurveModel.from_spot_model` reads only `lat_range`, so
a light curve simulated in `spotgp` from that model still places spots uniformly
in latitude.

Two choices give a different kernel in `spotgp` from the one the page draws, and
the page says so under the code when they are selected:

- `FullGeometryVisibilityFunction` has no `cn_sq_jax` hook, so `AnalyticKernel`
  uses the small-spot coefficients and `alpha_ref` changes only the simulated
  light curve. `FullGeometryLimbDarkenedVisibilityFunction` with `u=(0, 0)` puts
  finite spots into the kernel.
- `UniformDoubleHemisphereBand` sets `lat_range = (min, max)`, so the kernel's
  latitude quadrature covers the northern band only. The page integrates over
  both bands, which differs from `spotgp` when $I < 90^\circ$.
