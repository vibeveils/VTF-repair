"""Trains the small DXT artifact-removal CNN (JAX, CPU)."""
import os, sys, time, numpy as np, jax, jax.numpy as jnp, optax

CH, NL = int(sys.argv[1]) if len(sys.argv) > 1 else 32, 8
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
BS = 16

z = np.load(os.path.join(os.environ.get('VTFR_DATA', 'data'), 'pairs.npz'))
Xt, Yt, Xv, Yv = z['Xt'], z['Yt'], z['Xv'], z['Yv']
P = Xt.shape[1]
yy, xx = np.meshgrid(np.arange(P) % 4, np.arange(P) % 4, indexing='ij')
PHASE = jnp.asarray(np.stack([yy, xx], -1).astype(np.float32) / 3.0 - 0.5)


def init(key):
    params = []
    cin = 5
    for i in range(NL):
        cout = 3 if i == NL - 1 else CH
        key, k = jax.random.split(key)
        std = np.sqrt(2.0 / (9 * cin)) * (0.1 if i == NL - 1 else 1.0)
        params.append((jax.random.normal(k, (3, 3, cin, cout)) * std, jnp.zeros(cout)))
        cin = cout
    return params


def forward(params, x01):
    B = x01.shape[0]
    h = jnp.concatenate([x01 - 0.5, jnp.broadcast_to(PHASE, (B, P, P, 2))], -1)
    for i, (w, b) in enumerate(params):
        hp = jnp.pad(h, ((0, 0), (1, 1), (1, 1), (0, 0)), mode='edge')
        h = jax.lax.conv_general_dilated(hp, w, (1, 1), 'VALID', dimension_numbers=('NHWC', 'HWIO', 'NHWC')) + b
        if i < NL - 1:
            h = jnp.maximum(h, 0.1 * h)
    return x01 + h


def loss_fn(params, x, y):
    r = forward(params, x)
    return jnp.mean(jnp.sqrt((r - y) ** 2 + 1e-6))   # Charbonnier (smooth L1)


sched = optax.cosine_onecycle_schedule(STEPS, 2e-3, pct_start=0.05)
opt = optax.adam(sched)


@jax.jit
def step(params, st, x, y):
    l, g = jax.value_and_grad(loss_fn)(params, x, y)
    up, st = opt.update(g, st, params)
    return optax.apply_updates(params, up), st, l


@jax.jit
def val_mse(params, x, y):
    r = jnp.clip(forward(params, x), 0, 1)
    return jnp.mean((r - y) ** 2), jnp.mean((x - y) ** 2)


params = init(jax.random.PRNGKey(0))
st = opt.init(params)
rng = np.random.default_rng(0)
xv, yv = jnp.asarray(Xv / 255.0, jnp.float32), jnp.asarray(Yv / 255.0, jnp.float32)
t0 = time.time()
for it in range(1, STEPS + 1):
    idx = rng.integers(0, len(Xt), BS)
    x = jnp.asarray(Xt[idx] / 255.0, jnp.float32)
    y = jnp.asarray(Yt[idx] / 255.0, jnp.float32)
    params, st, l = step(params, st, x, y)
    if it % 250 == 0 or it == 20:
        m, m0 = val_mse(params, xv, yv)
        print(f'{it} loss {float(l):.5f} val psnr {-10*np.log10(float(m)):.2f} (decoded {-10*np.log10(float(m0)):.2f}) '
              f'{(time.time()-t0)/it:.2f}s/step', flush=True)
        np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dxt_restore_weights.npz'), n_layers=NL,
                 **{f'w{i}': np.asarray(w, np.float32) for i, (w, b) in enumerate(params)},
                 **{f'b{i}': np.asarray(b, np.float32) for i, (w, b) in enumerate(params)})
print('done')
