## 🚀Summary
Built an anime face morphing pipeline using a Denoising Diffusion Probabilistic Model (DDPM) to generate smooth transition GIFs between two input faces. 

This project implements semantic face morphing between two anime portraits using a **Denoising Diffusion Probabilistic Model (DDPM)**. Instead of relying on pixel-space which often produce ghosting or distorted features—the pipeline blends representations in the diffusion latent space and reconstructs coherent intermediate faces via reverse sampling.

### How It Works
1. **Latent Representation:** Map or encode both source faces (`face1` and `face2`) into the model's latent/noisy representation space via forward diffusion.
2. **Interpolation Sweep:** Vary an interpolation coefficient $\alpha$ from `0` to `1` (tried spherical linear interpolation and linear interpolation both to interpolate between the two latent states) to produce a sequence of blended latents.
3. **Denoising Synthesis:** Run the reverse DDPM denoising process on each interpolated latent to generate intermediate anime faces that transition smoothly from `face1` to `face2`.
4. **GIF Assembly:** Stitch the ordered frames into a looping transition GIF.



## 🚀Theory

**DDPM** (Denoising Diffusion Probabilistic Models) is a latent-variable generative model that learns data distributions by reversing a gradual noising process. Instead of generating samples in a single pass (like VAEs or GANs), it starts from isotropic Gaussian noise and iteratively denoises it over $T$ steps to synthesize realistic samples.

### 🧠Forward Process (Diffusion)

The forward process is a fixed Markov chain that gradually adds Gaussian noise to a data sample $x_0 \sim q(x_0)$ according to a variance schedule $\{\beta_t\}_{t=1}^T$ with $\beta_t \in (0, 1)$:

```math
q(x_t \mid x_{t-1}) = \mathcal{N}(x_t; \sqrt{1 - \beta_t}\, x_{t-1}, \beta_t \mathbf{I})
```

```math
q(x_{1:T} \mid x_0) = \prod_{t=1}^T q(x_t \mid x_{t-1})
```

Using $`\alpha_t = 1 - \beta_t`$ and $`\bar{\alpha}_t = \prod_{s=1}^t \alpha_s`$, any noised state $`x_t`$ can be sampled directly from $`x_0`$ in closed form:

```math
q(x_t \mid x_0) = \mathcal{N}(x_t; \sqrt{\bar{\alpha}_t}\, x_0, (1 - \bar{\alpha}_t)\mathbf{I})
```

```math
x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon, \quad \epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})
```

### 🧠Reverse Process (Denoising)

Because the true reverse transition $q(x_{t-1} \mid x_t)$ is intractable without knowing the full data distribution, DDPM learns a parameterized Markov chain starting from $p(x_T) = \mathcal{N}(x_T; \mathbf{0}, \mathbf{I})$:

```math
p_\theta(x_{0:T}) = p(x_T) \prod_{t=1}^T p_\theta(x_{t-1} \mid x_t)
```

```math
p_\theta(x_{t-1} \mid x_t) = \mathcal{N}(x_{t-1}; \mu_\theta(x_t, t), \Sigma_\theta(x_t, t))
```

With $`\Sigma_\theta(x_t, t)`$ commonly fixed to $`\sigma_t^2 \mathbf{I}`$ (e.g., $`\beta_t \mathbf{I}`$ or $`\tilde{\beta}_t \mathbf{I}`$) and a noise-prediction network $`\epsilon_\theta(x_t, t)`$, the mean is parameterized as:

```math
\mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}}\, \epsilon_\theta(x_t, t) \right)
```

### 🧠Training Objective

Optimizing the variational lower bound simplifies in practice to predicting the added noise $\epsilon$:

```math
\mathcal{L}_{\text{simple}}(\theta) = \mathbb{E}_{t, x_0, \epsilon}\left[\left\| \epsilon - \epsilon_\theta\left(\sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon, t\right) \right\|_2^2\right]
```

### 🛠️Algorithm 1: Training

1. **Repeat** until converged:
   - Sample $x_0 \sim q(x_0)$
   - Sample $t \sim \text{Uniform}(\{1, \dots, T\})$
   - Sample $\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$
   - Take a gradient descent step on:
     $$\nabla_\theta  \mathcal{L}_{\text{simple}}(\theta)$$

### 🛠️Algorithm 2: Sampling (Reverse Process)

1. Sample $x_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$
2. **For** $t = T, T-1, \dots, 1$ **do**:
   - Sample $z \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ if $t > 1$, else $z = \mathbf{0}$
   - Compute:
     $`x_{t-1} = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{1 - \alpha_t}{\sqrt{1 - \bar{\alpha}_t}}\, \epsilon_\theta(x_t, t) \right) + \sigma_t z`$
3. **Return** $x_0$
