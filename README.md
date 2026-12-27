# Emergent Property Inference in a two-dimensional linear system

*PyTorch reproduction, a numerical maximum-entropy benchmark and a decomposition of the KL divergence*

Given a connectivity matrix, it is straightforward to work out whether a two-dimensional linear system oscillates. I was interested in the inverse question. If all I specify is how quickly a population of systems should oscillate, grow and decay on average, what can I infer about the distribution of their connectivity matrices?

[Bittner et al. (2021)](https://elifesciences.org/articles/56265) approach this problem by maximising entropy subject to constraints on the behaviour of a mechanistic model. I reproduced their two-dimensional example in PyTorch. It left me with a second question. **Once the learned distribution passes the constraint checks, how close is it to the maximum-entropy distribution?**

In this example the matrix has only four entries. This made it possible to approach the same problem twice, first by training a normalising flow and then by integrating over the space of matrices independently of the flow. I used the second calculation as a numerical reference and split the KL divergence into discrepancies in the probabilities of different types of dynamics and discrepancies within those types.

All ten training runs passed the empirical stopping criterion. Their estimated KL divergences ranged from **0.350 to 5.306 nats**. The most useful comparison for me was between two runs which both recovered the two directions of rotation in almost equal proportions.

| Training seed | Clockwise given oscillation | Total KL (nats) | Within-region KL (nats) |
|---|---:|---:|---:|
| 5 | 48.75% | 0.350 | 0.341 |
| 6 | 49.36% | 1.436 | 1.426 |

Seed 6 was closer to equal rotation probabilities, yet its estimated KL was over four times as large. Across all ten runs, the within-region term accounted for **88.81%** of the total on average, giving each seed equal weight. These results concern the runs in this repository. I have not evaluated the authors' trained distributions.

**Contents** · [The inverse problem](#the-inverse-problem) · [Training the flow](#training-the-flow) · [Comparison with the paper and code](#comparison-with-the-paper-and-code) · [A saved model](#a-saved-model) · [The numerical benchmark](#the-numerical-benchmark) · [Where the KL comes from](#where-the-kl-comes-from) · [Ten training seeds](#ten-training-seeds) · [Geometry and limitations](#geometry-and-limitations) · [Repository structure](#repository-structure) · [Reproducing the results](#reproducing-the-results) · [Credits](#credits)

## The inverse problem

With the time constant set to one second, the dynamics are

```math
\dot x=Ax,\qquad A=\begin{pmatrix}z_1&z_2\\z_3&z_4\end{pmatrix},
\qquad z\in S=[-10,10]^4.
```

Write $`u=(z_1+z_4)/2`$, $`v=(z_1-z_4)/2`$ and $`\Delta=v^2+z_2z_3`$. The characteristic equation is $`(\xi-u)^2=\Delta`$. I use the eigenvalue with largest real part, breaking ties by taking the larger imaginary part. Writing it as $`\alpha+i\beta`$ gives

```math
(\alpha,\beta)=
\begin{cases}
(u,\sqrt{-\Delta}) & \Delta<0,\\
(u+\sqrt{\Delta},0) & \Delta\geq 0.
\end{cases}
```

For oscillatory systems, $`\alpha`$ sets the exponential envelope and $`\beta`$ is the angular frequency in radians per second. Frequency in Hz is $`f=\beta/(2\pi)`$. For real eigenvalues, $`\alpha`$ is the larger eigenvalue and the frequency statistic is zero. [lds.py](lds.py) computes both quantities analytically. At a repeated root it returns the exact forward value and avoids differentiating a square root at zero. The branch boundary is a set of measure zero under a continuous density.

Following Equation 29 of the paper, I use

```math
T(z)=\begin{pmatrix}\alpha\\\beta\\\alpha^2\\(\beta-2\pi)^2\end{pmatrix},
\qquad
\mu=\begin{pmatrix}0\\2\pi\\0.25^2\\(\pi/5)^2\end{pmatrix}.
```

The problem is to find a density on matrix entries, relative to Lebesgue measure, solving

```math
\max_p H(p)=-\int_S p(z)\log p(z)\,dz,
\qquad \int_S p(z)\,dz=1,\quad p\geq0,\quad \mathbb E_p[T]=\mu.
```

All logarithms are natural. The choice of coordinates and bounds matters for differential entropy. On this box the unconstrained maximum is $`4\log 20`$, attained by the uniform density.

The constraints apply across matrices. Individual systems can grow or decay and need not oscillate at exactly 1 Hz. Also, the last statistic is centred on the **target**. In Hz,

```math
\mathbb E[(f-1)^2]=\mathrm{Var}(f)+(\mathbb E[f]-1)^2.
```

It equals the variance when the mean is 1 Hz. The prose around Equation 29 gives a variance of $`0.1\,\mathrm{Hz}^2`$. Dividing the angular variance in the equation by $`(2\pi)^2`$ gives $`0.01\,\mathrm{Hz}^2`$, or a standard deviation of $`0.1\,\mathrm{Hz}`$. I used the equation.

## Training the flow

### A density over matrices

Let $`X\sim\mathcal N(0,I_4)`$ and $`z=g_\theta(X)`$ have density $`q_\theta`$. Change of variables gives

```math
\log q_\theta(g_\theta(X))=\log\phi(X)-\log|\det J_{g_\theta}(X)|,
```

where $`\phi`$ is the base density. Taking the negative expectation gives the estimator used in [entropy.py](entropy.py),

```math
\widehat H(q_\theta)=2\log(2\pi e)+\frac1N\sum_{j=1}^N\log|\det J_{g_\theta}(X_j)|.
```

The base entropy is known analytically. Only the change in volume needs sampling.

[realnvp.py](realnvp.py) composes three affine coupling layers. Splitting the input into two pairs gives the map

```math
(a,b)\longmapsto (a,b\odot\exp s(a)+t(a)).
```

Its Jacobian is block triangular, so the log absolute determinant is just $`\sum_i s_i(a)`$. The inverse uses the unchanged pair to evaluate the same functions. I initially used [separate networks](coupling.py) for scale and translation. Following a suggestion from Yurii Handziuk, I used [one network per coupling layer](shared_coupling.py) with two hidden layers of 50 ReLU units and four outputs. Scale and translation share hidden layers. Different coupling layers have their own parameters.

Two [Glow-style mixing layers](glow.py) change which linear combinations the next coupling sees. For $`W=PLU`$ with unit diagonal in $`L`$, the log absolute determinant is $`\sum_i\log|U_{ii}|`$. The signs of the diagonal are fixed and their log magnitudes are learned. A [diagonal affine map](post_affine.py) then rescales and shifts each coordinate before the [bounded map](bounded.py) $`z_i=10\tanh y_i`$. Its log derivative is evaluated using softplus to avoid taking the logarithm of a rounded zero near saturation.

I first fit the bounded flow towards an isotropic Gaussian of standard deviation 5 by minimising $`-H(q_\theta)+\mathbb E_{q_\theta}\|z\|^2/50`$. This is Gaussian reverse KL up to a constant. [Initialisation](initialisation.py) uses 10,000 Adam updates. EPI starts with a fresh optimiser.

### Why split a mini-batch?

Write $`r(q)=\mathbb E_q[T]-\mu`$. With training multipliers $`\eta`$ and penalty $`c>0`$, the augmented Lagrangian is

```math
\mathcal L=-H(q_\theta)+\eta^\top r(q_\theta)+\frac c2\|r(q_\theta)\|^2.
```

Even if the batch residual $`\hat r`$ is unbiased, squaring it introduces a term that generally depends on $`\theta`$,

```math
\mathbb E\|\hat r\|^2=\|r\|^2+\frac1N\mathrm{tr}\,\mathrm{Cov}_{q_\theta}(T).
```

Differentiating the naïve batch penalty therefore also differentiates the sampling variance. If $`J_r`$ is the residual Jacobian, the gradient we want is $`cJ_r^\top r`$. Following the paper's split-batch construction, [augmented_lagrangian.py](augmented_lagrangian.py) uses two independent half-batches and differentiates

```math
c\,\hat r_1^\top\mathrm{stopgrad}(\hat r_2).
```

Only the first factor contributes a derivative. Under the usual interchange of differentiation and expectation, independence gives $`c\,\mathbb E[J_{\hat r_1}]^\top\mathbb E[\hat r_2]=cJ_r^\top r`$. This explains both the missing factor of a half and why the logged surrogate value should not be read as the augmented Lagrangian itself. The linear term uses the entire batch.

### Outer updates and stopping

[train.py](train.py) starts with $`\eta=0`$ and $`c=10^{-3}`$. Each outer epoch contains 2,500 Adam steps with batches of 500 and learning rate $`10^{-3}`$. At the end of each epoch, 200 fresh batches of 500 give residuals $`\hat r^{(j)}`$. For each component the empirical two-tailed statistic is

```math
p_i=2\min\left\{\frac{\#\{j:\hat r_i^{(j)}<0\}}{200},
\frac{\#\{j:\hat r_i^{(j)}>0\}}{200}\right\}.
```

Training stops at the first epoch for which every $`p_i>0.05/4`$, or reaches the cap of 20 epochs. With 200 batches, just two estimates on each side of zero suffice for a component to pass. This is an empirical stopping rule. It certifies neither exact feasibility nor entropy optimality.

If training continues, a separate sample of 8,192 gives the update $`\eta\leftarrow\eta+c\hat r`$. A Welch test compares 200 current squared residual norms with the previous set multiplied by 0.25. For a positive test statistic, $`c`$ is multiplied by four with probability $`1-p/2`$, where $`p`$ is the two-sided Welch p-value. Otherwise $`c`$ stays fixed. The deterministic helper in the file is unused.

## Comparison with the paper and code

I used the [paper](https://doi.org/10.7554/eLife.56265), particularly pp. 20–23 and Figure 1 supplements 1–3, alongside the authors' [2D script](https://github.com/cunningham-lab/epi/blob/38febae/scripts/LDS_2D/lds_epi.py), [training loop](https://github.com/cunningham-lab/epi/blob/38febae/epi/models.py) and [flow implementation](https://github.com/cunningham-lab/epi/blob/38febae/epi/normalizing_flows.py) at `38febae`. The two sources differ in several places.

| Setting | Paper | Released 2D code | This reproduction |
|---|---|---|---|
| Epoch selection | Greatest entropy among converged epochs | First passing epoch | First passing epoch |
| Adam state between outer epochs | Reset momentum | Retained | Retained |
| Penalty comparison | Norms, factor 0.25 | Squared norms, factor 0.25 | Squared norms, factor 0.25 |
| Probability of increasing penalty | $`1-p`$ as described | $`1-p/2`$ if $`t>0`$, else zero | Same as released code |
| Updates per epoch | 2,000 in supplement 1 | 2,500 | 2,500 |
| Epoch cap | Unspecified for this example | 10 | 20 |
| Growth-rate variance | $`0.25^2`$ | $`0.5^2`$ | $`0.25^2`$ |
| Multiplier update | Batch of size $`n`$ | Last training batch of 500 | New batch of 8,192 |

The script and this implementation both start with $`c=10^{-3}`$. The script need not be the configuration used for the published figures. Its [statistic function](https://github.com/cunningham-lab/epi/blob/38febae/epi/example_eps.py) also orders the entries differently, putting the squared growth rate second.

The shared conditioner, learned LU mixing, post-affine transformation, support map, Welch update and empirical sign test all have counterparts in the release. My implementation uses PyTorch, double precision during training and a positive exponential post-affine scale. The release uses TensorFlow Probability and a directly trainable scale. I have not isolated the effect of the stopping rule or the other differences.

## A saved model

The following plots illustrate one saved model, [epi_model.pt](results/epi_model.pt), trained separately from seeds 0–9. The convergence plot records the original training run. The connectivity and eigenvalue plots use 50,000 draws, the trajectories use six, and the KL calculation uses 100,000. The scripts reset the random seed, so these samples should not be treated as independent replications.

![Entropy, residuals, multipliers, penalty and gradient surrogate over training](figures/epi_convergence.png)

*Training diagnostics.* The residual norm falls over the outer epochs as the penalty increases in steps. The entropy estimate falls gradually for most of training, then drops sharply from about 7 nats at the start of the final epoch, after roughly 30,000 updates. It fluctuates mostly between 4 and 6 nats from then on. The drop coincides with the last penalty increase, but I have not tested whether that caused it. The saved model's entropy, estimated separately from 100,000 draws, is 4.91 nats. An initially high entropy is possible because the early distributions are far from satisfying the constraints.

![Diagonal entries concentrated along opposite values and two off-diagonal branches](figures/connectivity.png)

*Connectivity.* The sample correlations were $`-0.967`$ for $`(z_1,z_4)`$ and $`-0.897`$ for $`(z_2,z_3)`$. On the oscillatory region, a small growth rate requires $`z_1\approx-z_4`$. The lines in panel (a) show constant half-trace $`u`$, which differs from the primary growth rate for distinct real roots.

For fixed off-diagonal entries supporting oscillation, $`\beta^2=-z_2z_3-v^2`$ is largest at $`z_1=z_4`$. The dashed curve in panel (b) is therefore $`-z_2z_3=4\pi^2`$. It marks where the **maximum attainable** frequency is 1 Hz. Away from equal diagonals, the same off-diagonal pair gives a lower frequency or real eigenvalues.

![Eigenvalue pairs and marginal histograms of growth rate and frequency](figures/eigenvalues.png)

*Eigenvalues.* The sample mean and standard deviation were $`0.0063`$ and $`0.2520`$ per second for growth, and $`1.0022`$ and $`0.0974`$ Hz for frequency. The crosses mark the target pair $`\pm2\pi i`$. The frequency histogram includes a point mass at zero from the 0.196% of draws with real eigenvalues. Its bin height depends on bin width.

![Six sampled time series paired with their oriented phase portraits](figures/learned_dynamics.png)

*Dynamics.* [dynamics.py](dynamics.py) evaluates $`x(t)=e^{tA}x(0)`$ over five seconds from $`x(0)=(1,0)^\top`$. Systems 1 and 3 spiral outwards in opposite directions. The other four spiral inwards. At the initial point the vertical velocity is $`z_3`$, which gives a direct way to read the direction of rotation.

## The numerical benchmark

The difficulty with using the learned entropy as a diagnostic is that the relevant maximum is unknown. The uniform bound ignores the constraints. For this system I could compute a much more informative reference by exploiting the geometry of the eigenvalues.

### From a density to four multipliers

Adding $`\lambda^\top(\mathbb E_p[T]-\mu)`$ and a normalisation multiplier to the entropy functional gives the stationarity condition

```math
-\log p(z)-1+\lambda^\top T(z)+\lambda_0=0.
```

Normalisation then gives the exponential family and its partition function,

```math
p_\lambda(z)=\frac{\exp(\lambda^\top T(z))}{Z(\lambda)},\qquad
Z(\lambda)=\int_S\exp(\lambda^\top T(z))\,dz.
```

Here $`\lambda`$ appears with a positive sign in the exponent. The training objective minimises $`-H+\eta^\top r`$ before adding the penalty, so its multiplier convention has the opposite sign. The stochastic multipliers of a restricted flow fit need not equal the negatives of the numerical dual solution.

Write $`\psi=\log Z`$. For any feasible density $`p`$,

```math
D_{\mathrm{KL}}(p\Vert p_\lambda)
=\psi(\lambda)-\lambda^\top\mu-H(p)\geq 0.
```

Hence $`F(\lambda)=\psi(\lambda)-\lambda^\top\mu`$ bounds every feasible entropy from above. If $`p_{\lambda^*}`$ matches the moments, it attains this bound and is the unique maximiser up to equality almost everywhere. Write $`p^*=p_{\lambda^*}`$.

Since $`T`$ is bounded on the box, differentiating under the integral gives $`\nabla Z=\int_S T\exp(\lambda^\top T)\,dz`$. Dividing by $`Z`$ and differentiating once more yields

```math
\nabla F=\mathbb E_{p_\lambda}[T]-\mu,\qquad
\nabla^2 F=\mathbb E_{p_\lambda}[TT^\top]
-\mathbb E_{p_\lambda}[T]\mathbb E_{p_\lambda}[T]^\top.
```

The Hessian is a covariance matrix, hence positive semidefinite. The dual is convex and its gradient is precisely the moment residual. The remaining problem is evaluating a four-dimensional integral accurately enough for the optimisation.

### Integrating out two coordinates

The change $`(z_1,z_4)=(u+v,u-v)`$ contributes a Jacobian factor of 2 and gives $`|v|\leq 10-|u|`$. The other two entries enter the eigenvalues only through their product. For $`s=z_2z_3`$, fixing $`s`$ gives $`|s|/10\leq |z_2|\leq10`$ and a Jacobian factor $`1/|z_2|`$. Integrating over both signs of $`z_2`$ gives $`2\log(100/|s|)`$ for $`0<|s|<100`$.

This leaves two different changes of variable according to the sign of $`\Delta`$. Write $`T(a,b)`$ for the statistics evaluated at $`(\alpha,\beta)=(a,b)`$.

**Oscillatory region.** Here $`s=-(\beta^2+v^2)`$, so $`|ds|=2\beta\,d\beta`$ at fixed $`v`$. Symmetry in $`v`$ gives

```math
G_{\rm osc}(u,\beta)=16\beta\int_0^D\log\frac{100}{\beta^2+v^2}\,dv,
\qquad D=\min(10-|u|,\sqrt{100-\beta^2}).
```

Integrating by parts gives

```math
G_{\rm osc}=16\beta\left[D\log\frac{100}{\beta^2+D^2}+2D-2\beta\arctan(D/\beta)\right].
```

Thus $`Z_{\rm osc}`$ is the integral of $`G_{\rm osc}\exp(\lambda^\top T(u,\beta))`$ over $`[-10,10]\times[0,10]`$.

**Real region.** Put $`d=\sqrt{\Delta}`$. Then $`s=d^2-v^2`$, $`\alpha=u+d`$ and $`\beta=0`$. The corresponding weight is

```math
G_{\rm real}(u,d)=16d\int_L^U\log\frac{100}{|d^2-v^2|}\,dv,
\qquad L=\sqrt{\max(0,d^2-100)},\quad U=10-|u|.
```

The weight is zero for $`L>U`$. The logarithmic singularity at $`v=d`$ is integrable. [partition.py](partition.py) evaluates the antiderivative

```math
v\log 100+(d-v)\log|d-v|-(d+v)\log|d+v|+2v
```

at the endpoints, using the continuous extension $`0\log 0=0`$. Integrating $`G_{\rm real}\exp(\lambda^\top T(u+d,0))`$ over $`[-10,10]\times[0,10\sqrt2]`$ gives $`Z_{\rm real}`$. The full partition function is the sum of the two contributions.

### Quadrature and optimisation

Both integrals now admit tensor-product Gauss–Legendre quadrature with $`n`$ nodes per axis. The geometric factors, integration weights and statistics can all be precomputed. For positive combined weights $`A_j`$, the calculation is

```math
\log Z\approx\mathrm{logsumexp}_j(\log A_j+\lambda^\top T_j).
```

Normalising the same terms gives the weights for the gradient and covariance. Starting from zero, the solver computes $`\nabla^2F\,h=\nabla F`$ and tries $`\lambda-sh`$ with $`s=1`$. It halves $`s`$ until the Armijo decrease condition $`F(\lambda-sh)\leq F(\lambda)-10^{-4}s\nabla F^\top h`$ holds. The gradient-norm tolerance is $`10^{-10}`$ with a cap of 100 Newton steps.

I first optimised on the **oscillatory region alone**. The distinction between solving the discretised problem and resolving the integral shows up even in this calculation.

| Nodes per axis | Oscillatory dual minimum (nats) | Gradient norm |
|---:|---:|---:|
| 50 | Infeasible grid | — |
| 100 | 7.041728686494 | $`7.28\times10^{-15}`$ |
| 200 | 7.041735657144 | $`6.11\times10^{-15}`$ |
| 400 | 7.041735657144 | $`3.16\times10^{-14}`$ |
| 800 | 7.041735657144 | $`6.57\times10^{-15}`$ |

At $`n=50`$ even the smallest sampled $`u^2`$ exceeds $`0.25^2`$. No choice of weights can recover that moment. At $`n=100`$ the gradient is already close to machine precision while the entropy still changes by about $`7\times10^{-6}`$ nats on refinement.

Two further checks address different sources of error. At a test multiplier the analytical gradient and Hessian agreed with automatic differentiation to maximum absolute errors of $`7.3\times10^{-14}`$ and $`8.5\times10^{-13}`$. At $`\lambda=0`$ the two integrals should sum to the box volume $`20^4`$. The relative volume error fell from $`2.95\times10^{-4}`$ at 50 nodes to $`1.25\times10^{-6}`$ at 800. Agreement of derivatives checks the discretised objective. Stability under refinement is numerical evidence for the integration accuracy.

### Why include the real region?

At $`\beta=0`$, the fourth statistic is $`4\pi^2`$. For $`\lambda_3<0`$, maximising the quadratic in $`\alpha`$ gives

```math
Z_{\rm real}(\lambda)\leq 20^4\exp\left(4\pi^2\lambda_4-\frac{\lambda_1^2}{4\lambda_3}\right).
```

At the exact oscillatory optimum, the increase in the optimal dual value from adding the real region lies between zero and $`\log(1+Z_{\rm real}/Z_{\rm osc})`$ evaluated there. The lower bound follows from pointwise ordering of the objectives, the upper bound from evaluating the full objective at the restricted minimiser. Substituting the numerical oscillatory solution gives an upper-bound estimate of about $`2.43\times10^{-19}`$ nats. The quadrature error is a separate issue.

The standalone [partition.py](partition.py) run also evaluates the real probability on successively finer grids with the oscillatory solution fixed. For **all KL calculations**, [decomposition.py](decomposition.py) and [experiments.py](experiments.py) instead concatenate the two quadrature grids and optimise the full dual at $`n=400`$. The resulting numerical reference is

```math
\lambda^*\approx(0,\ 0.2610,\ -8.0000,\ -1.1940)^\top,\qquad
H(p^*)\approx 7.041735657144\ \text{nats},
```

```math
v_3=P_{p^*}(\beta=0)=\frac{Z_{\rm real}}{Z_{\rm osc}+Z_{\rm real}}
\approx4.2234\times10^{-21}.
```

The entropy agrees with the oscillatory calculation to the digits shown. For KL the distinction is essential. A flow assigning positive probability to real eigenvalues would have **infinite** KL divergence to a reference excluding them entirely.

## Where the KL comes from

### Correcting for imperfect constraints

The proof of optimality used feasibility. A trained flow $`q`$ generally has $`r(q)\ne0`$. Substituting $`\mathbb E_q[T]=\mu+r(q)`$ into the definition gives

```math
\begin{aligned}
D_{\rm KL}(q\Vert p_\lambda)
&=-H(q)+\log Z(\lambda)-\lambda^\top\mathbb E_q[T]\\
&=F(\lambda)-H(q)-\lambda^\top r(q).
\end{aligned}
```

This identity holds for any finite $`\lambda`$ here, with exact expectations and partition function. At a moment-matching solution it becomes

```math
D_{\rm KL}(q\Vert p^*)=H(p^*)-H(q)-{\lambda^*}^\top r(q).
```

The signed correction can move the raw gap either way. The code uses the numerical **dual value** for the first term. In general $`F(\lambda)-H(p_\lambda)=\lambda^\top r(p_\lambda)`$, which vanishes at a moment match. The reported results combine quadrature and numerical optimisation with Monte Carlo estimates of flow entropy, residuals and region probabilities.

### Separating region probabilities from conditional distributions

For complex eigenvalues, $`z_2z_3<-v^2`$, so the off-diagonal entries must have opposite signs. The converse fails. I therefore classify each matrix using the eigenvalues as well as the signs.

| Region | Condition | CSV probability |
|---|---|---|
| $`S_1`$ clockwise | $`\beta>0,\ z_2>0,\ z_3<0`$ | `w1` or `mode_1` |
| $`S_2`$ anticlockwise | $`\beta>0,\ z_2<0,\ z_3>0`$ | `w2` or `mode_2` |
| $`S_3`$ real eigenvalues | $`\beta=0`$ | `w3` |

Write $`w_i=q(S_i)`$ and $`v_i=p^*(S_i)`$, and let $`q_i,p_i^*`$ denote the respective conditional densities. Flipping the signs of both off-diagonal entries preserves the box, volume and statistics while exchanging the oscillatory regions. Thus $`v_1=v_2=(1-v_3)/2`$.

On $`S_i`$, the density ratio factors as $`(w_i/v_i)(q_i/p_i^*)`$. Taking logs and integrating gives the chain rule

```math
D_{\rm KL}(q\Vert p^*)=\sum_i w_i\log\frac{w_i}{v_i}
+\sum_i w_i D_{\rm KL}(q_i\Vert p_i^*).
```

Now condition on oscillation. Write $`\rho=w_1/(1-w_3)`$ and let $`B(a,b)=a\log(a/b)+(1-a)\log((1-a)/(1-b))`$ denote Bernoulli KL. Substitution of $`w_1=(1-w_3)\rho`$ and $`w_2=(1-w_3)(1-\rho)`$ gives

```math
\begin{aligned}
D_{\rm real}&=B(w_3,v_3),\\
D_{\rm rotation}&=(1-w_3)B(\rho,1/2),\\
D_{\rm within}&=\sum_{i=1}^3w_iD_{\rm KL}(q_i\Vert p_i^*),\\
D_{\rm total}&=D_{\rm real}+D_{\rm rotation}+D_{\rm within}.
\end{aligned}
```

Rotation is weighted by how often the flow oscillates. The first two terms are calculated from probabilities and checked against the direct three-category KL. The within-region term is obtained **by subtraction**. It measures the combined conditional discrepancy. It cannot tell us which conditional density differs most, or whether all three differ appreciably.

For the separate saved checkpoint, [decomposition.py](decomposition.py) gave 50.794% clockwise, 49.021% anticlockwise and 0.185% real across 100,000 draws. Estimated total KL was **2.12 nats** with a Monte Carlo standard error of roughly 0.02 nats. About 0.073 nats came from real versus oscillatory mass, 0.00016 from rotation and 2.04 from within regions. This estimate exceeded nine of the ten seed estimates. The plots above illustrate this particular fit.

## Ten training seeds

[experiments.py](experiments.py) trains a new flow for each seed from 0 to 9. All ten passed after 12–14 epochs. Each model was then evaluated on 100,000 fresh samples. The mean of the ten estimated mean frequencies was 0.9987 Hz. The corresponding mean growth rate was $`-0.0091`$ per second. The [full results](results/epi_decomposition.csv) retain each run separately.

Mean learned entropy was 5.70455 nats. The mean raw gap of 1.33719 nats became 1.38575 nats after subtracting the mean signed correction of $`-0.04856`$ nats.

| KL component | Mean (nats) | Mean share per seed |
|---|---:|---:|
| Real versus oscillatory | 0.02039 | 1.73% |
| Rotation imbalance | 0.10356 | 9.46% |
| Within regions | 1.26180 | 88.81% |
| **Total** | **1.38575** | **100%** |

![Stacked KL contributions for each seed in nats and as percentages](figures/kl_decomposition.png)

*Absolute and relative contributions.* The within-region share ranged from 70.64% for seed 3 to 99.29% for seed 6. Averaging the ten ratios gives 88.81%. Dividing the sum of within-region KLs by the sum of total KLs gives 91.06%, since larger total KLs then carry more weight.

### A small probability with two different effects

The mean estimated real probability was 0.0528%, many orders of magnitude above the benchmark. In $`D_{\rm real}`$ the large log ratio is multiplied by $`w_3`$ and the complementary event also enters. For seed 0, $`w_3=0.0015`$ gives about 0.059 nats out of 5.306.

The same probability has a direct interpretation in the frequency constraint. In Hz, each real system contributes $`(0-1)^2=1`$ to the target-centred squared deviation. Hence

```math
\mathbb E_q[(f-1)^2]=w_3+(1-w_3)\mathbb E_q[(f-1)^2\mid\beta>0].
```

For seed 0, the atom at zero alone contributes $`0.0015\,\mathrm{Hz}^2`$, or **15% of the target**. A small share of KL can coexist with a sizeable contribution to a particular moment.

### Does recovering the rotation probabilities go with a better conditional fit?

Correlating rotation KL with total KL would put the same term on both sides. I compared rotation KL with within-region KL instead. Both still depend on the learned region weights, so this does not make them statistically independent.

![Rotation KL on a logarithmic horizontal axis against within-region KL with training seed labels](figures/kl_rotation_within.png)

*Each point is one training run.* The logarithmic scale separates small rotation discrepancies. The Pearson coefficient uses the original values in nats. Spearman uses their ranks.

| Runs included | Pearson | Spearman |
|---|---:|---:|
| All ten | 0.458 | 0.139 |
| Excluding seed 0 | −0.393 | −0.183 |
| Excluding seed 5 | 0.416 | −0.067 |

Seed 0 has the largest value on both axes. Omitting it reverses both signs. Omitting seed 5 also reverses the rank correlation. The full leave-one-out calculation is printed by [plot_decomposition.py](plot_decomposition.py). I retained all ten seeds in the main analysis. These observations give little basis for inferring a stable association across runs.

## Geometry and limitations

### A topological observation

One connection I found particularly interesting was with topology.
Continuous maps preserve path-connectedness. Since the Gaussian base
distribution has path-connected support, its image under the normalising
flow must also be path-connected.

Consider a continuous path in parameter space connecting a clockwise
oscillatory system to an anticlockwise one. By the intermediate value
theorem, $`z_2`$ must pass through zero. At this point,

```math
\Delta = v^2 + z_2 z_3 = v^2 \geq 0,
```

so the path necessarily intersects the real-eigenvalue region.
In exact arithmetic, the flow architecture used here maps
$`\mathbb{R}^4`$ onto the open box $`(-10,10)^4`$.

What interested me was how little probability a connection needs to carry. The flow can stretch a region of very small base probability between two concentrations of mass. The full benchmark also has positive density throughout the box. Connectedness alone gives no positive lower bound on **excess** real probability. The faint connection in the off-diagonal projection cannot establish the probability structure in four dimensions or explain why these runs put more mass there.

### Limitations and future work

The low dimension and analytical eigenvalues made this benchmark practical. The reduction depends on this system's specific geometry. The ten runs separate empirical convergence from distributional accuracy, but they do not separate optimisation effects from restrictions of the flow family. Monte Carlo error varies with the fitted model and the saved checkpoint's standard error cannot be assigned to every seed.

A controlled comparison of shared and separate conditioners, or of retaining and resetting Adam state, would help isolate those choices. I would also like to resolve the individual conditional contributions and investigate the geometry of the real region. There is no controlled architecture comparison in these results.

## Repository structure

I keep the Python scripts in the repository root. They cover training, the numerical benchmark, analysis and plotting. The plots are in `figures/` and the saved model and ten-seed results are in `results/`. I keep the earlier dataset in `results/archive/` and my handwritten derivations in `notes/`.

## Reproducing the results

Run commands from the repository root. The examples use a macOS or Linux shell.

```bash
git clone https://github.com/aayushk-quant/epi-reproduction.git
cd epi-reproduction
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

[requirements.txt](requirements.txt) pins the five direct dependencies to `torch==2.14.1`, `numpy==2.5.4`, `scipy==1.18.1`, `pandas==3.0.6` and `matplotlib==3.11.2`. For non-interactive plotting, run `export MPLBACKEND=Agg` before the plotting commands. Matplotlib may warn that it cannot display a window. The figures are saved before `show()`.

### Using the supplied results

No training is needed for these commands. **Plotting replaces the corresponding PNG and PDF files** in `figures/`.

| Command | Input and output |
|---|---|
| `python plot_decomposition.py` | Reads `results/epi_decomposition.csv`, checks the component sums, prints correlations and leave-one-out results, and writes `figures/kl_decomposition` and `figures/kl_rotation_within` figures. |
| `python analyse.py` | Loads `results/epi_model.pt`, prints moments, correlations and region probabilities, checks analytical eigenvalues against a numerical eigensolver, and writes `figures/connectivity` and `figures/eigenvalues` figures. |
| `python dynamics.py` | Checks a unit-frequency rotation, loads `results/epi_model.pt` and writes `figures/learned_dynamics` figures for six sampled matrices. |
| `python partition.py` | Runs the oscillatory optimisation, derivative checks, grid refinements, real-region bound, volume checks and real probability calculation. Prints results without loading a checkpoint. |
| `python decomposition.py` | Recomputes the full benchmark, loads `results/epi_model.pt` and prints the saved-model decomposition and categorical KL check. |

The canonical dataset is [epi_decomposition.csv](results/epi_decomposition.csv). Its `mode_imbalance` is the absolute difference between the two unconditional oscillatory probabilities. [results/archive/epi_experiments.csv](results/archive/epi_experiments.csv) is an earlier run using opposite signs alone and different mode numbering. Its leftover probability is not the real-eigenvalue probability. I have kept the two datasets separate.

Installation, `pip check`, saved-model analysis, dynamics, the standalone partition calculation and the decomposition plots and correlations were checked in a fresh Python 3.12 environment on Apple Silicon. The saved-model KL output came from an earlier execution. Full training and the ten-seed experiment were not rerun in that fresh environment.

### Training again

Use a separate clone if you want to preserve the supplied outputs.

- `python train.py` trains a single model with seed 42. It writes or replaces `results/epi_model.pt`, `results/epi_history.pt` and the `figures/epi_convergence.png` and `figures/epi_convergence.pdf` figures.
- `python plot_convergence.py` requires `results/epi_history.pt` and replaces the convergence figures in `figures/`. The original run's figure was retained, but its history was not saved. The model weights alone cannot regenerate that training trace.
- `python experiments.py` computes the full reference once and trains seeds 0–9. It **overwrites `results/epi_decomposition.csv` after the first seed** and rewrites it after each subsequent seed. An interrupted run can leave a partial CSV. It does not save ten checkpoints. Run `python plot_decomposition.py` afterwards to plot the new results.

Component checks are also available by running `python realnvp.py` for reconstruction, log determinants, Jacobians and gradients. The numerical results depend on stochastic optimisation and sampling. The seeds identify the runs and do not guarantee bitwise agreement across environments.

## Credits

- Sean R. Bittner et al. (2021), [*Interrogating theoretical models of neural computation with emergent property inference*](https://doi.org/10.7554/eLife.56265), eLife 10:e56265. [Authors' implementation](https://github.com/cunningham-lab/epi/tree/38febae).
- Laurent Dinh, Jascha Sohl-Dickstein and Samy Bengio, [*Density estimation using Real NVP*](https://arxiv.org/abs/1605.08803).
- Diederik P. Kingma and Prafulla Dhariwal, [*Glow: Generative Flow with Invertible 1×1 Convolutions*](https://arxiv.org/abs/1807.03039).

My [handwritten derivations](notes/EPI_Derivations.pdf) are included as working notes. They record how the project developed, so some early pages contain slips or superseded steps. Where they differ from this README or the code, follow the README and the code.

I undertook this project in my own time alongside my MSc. I worked through the derivations, implemented the flow and training procedure in PyTorch, ran the experiments and investigated how the probability of each type of dynamics relates to the distribution within it. I am grateful to Yurii Handziuk for suggesting the shared scale and translation network.

I used AI assistants throughout for mathematical tutoring, suggestions and debugging. This included guidance on the benchmark and KL identities, numerical implementation and substantial help writing validation and plotting code. I reviewed and edited this README, which was drafted with AI assistance.
