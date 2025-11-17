# Toy model illustrating the notion that distributing extinction across moderately similar contexts will allow it to generalize better, 
# especially to a test context that is itself only moderately similar to the acquisition context.
import numpy as np
import matplotlib.pyplot as plt

def gaussian2d(X, Y, mx, my, sigma):
    return np.exp(-((X - mx)**2 + (Y - my)**2) / (2.0 * sigma**2))

def context_pos(similarity, angle_rad):
    r = 1.0 - float(similarity)  # larger distance => lower similarity
    return r * np.cos(angle_rad), r * np.sin(angle_rad)

def build_surfaces(sim_AB=0.95, sim_AC=0.80,
                   sigma_A=0.45, sigma_B=0.18, alpha_ext=1.0,
                   grid_lim=0.75, n=400):
    x = np.linspace(-grid_lim, grid_lim, n)
    y = np.linspace(-grid_lim, grid_lim, n)
    X, Y = np.meshgrid(x, y)

    # Centers
    Ax, Ay = 0.0, 0.0
    B_angles = [0.0, np.pi/2, np.pi, 3*np.pi/2]  # 4 extinction contexts
    B_centers = [context_pos(sim_AB, th) for th in B_angles]
    Cx, Cy = context_pos(sim_AC, 3*np.pi/4)      # test context

    # Fields
    GA = gaussian2d(X, Y, Ax, Ay, sigma_A)        # acquisition
    GE = np.zeros_like(GA)                        # multi-context extinction (sum of extinction blobs)
    for (bx, by) in B_centers:
        GE += gaussian2d(X, Y, bx, by, sigma_B)
    GE *= alpha_ext

    fear = np.clip(GA - GE, 0.0, None)            # net fear (ReLU)

    return X, Y, GA, GE, fear, (Ax,Ay), B_centers, (Cx,Cy)

def plot_surfaces(sim_AB=0.95, sim_AC=0.80,
                  sigma_A=0.45, sigma_B=0.18, alpha_ext=1.0):
    X, Y, GA, GE, fear, Apos, Bpos, Cpos = build_surfaces(sim_AB, sim_AC, sigma_A, sigma_B, alpha_ext)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for ax in axes:
        ax.set_aspect('equal')
        ax.set_xticks([]); ax.set_yticks([])

    im0 = axes[0].imshow(GA, extent=[X.min(), X.max(), Y.min(), Y.max()], origin='lower', vmin=0, vmax=1)
    axes[0].set_title("Acquisition field (A)")
    axes[0].plot([Apos[0]],[Apos[1]], 'wo', ms=6, mec='k', label='A')
    fig.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(GE, extent=[X.min(), X.max(), Y.min(), Y.max()], origin='lower', vmin=0, vmax=1)
    axes[1].set_title("Extinction field (B1,...,B4; overlap(A,B)=%.2f)" % sim_AB)
    for (bx,by) in Bpos:
        axes[1].plot([bx],[by], 'wo', ms=6, mec='k')
    fig.colorbar(im1, ax=axes[1], fraction=0.046)

    im2 = axes[2].imshow(fear, extent=[X.min(), X.max(), Y.min(), Y.max()], origin='lower', vmin=0, vmax=0.75)
    axes[2].set_title("Net fear = ReLU(Acq - Ext)")
    axes[2].plot([Apos[0]],[Apos[1]], 'wo', ms=6, mec='k')
    for (bx,by) in Bpos:
        axes[2].plot([bx],[by], 'wo', ms=6, mec='k')
    axes[2].plot([Cpos[0]],[Cpos[1]], 'rx', ms=8, mew=2, label='C')
    axes[2].legend(loc='upper right', framealpha=0.9)
    fig.colorbar(im2, ax=axes[2], fraction=0.046)
    plt.show()

def fear_at_point(fear_surface, X, Y, px, py):
    ix = np.argmin(np.abs(X[0, :] - px))
    iy = np.argmin(np.abs(Y[:, 0] - py))
    return float(fear_surface[iy, ix])

def sweep_optimal_similarity(sim_AB_vals=np.linspace(0.6, 0.99, 40),
                             sim_AC=0.80, sigma_A=0.45, sigma_B=0.18, alpha_ext=1.0):
    vals = []
    for s in sim_AB_vals:
        X, Y, GA, GE, fear, Apos, Bpos, Cpos = build_surfaces(s, sim_AC, sigma_A, sigma_B, alpha_ext)
        Cfear = fear_at_point(fear, X, Y, Cpos[0], Cpos[1])
        vals.append(Cfear)

    plt.figure(figsize=(6,4))
    plt.plot(sim_AB_vals, vals, marker='o')
    plt.xlabel("Similarity(A, B_i)")
    plt.ylabel("Fear at C")
    plt.title(f"Renewal at C vs A–B similarity (Similarity(A,C)={sim_AC:.2f})")
    plt.ylim(0, 1.05*np.max(vals))
    plt.grid(True, alpha=0.3)
    plt.show()

if __name__ == "__main__":
    # 3-panel illustration at fixed similarities
    plot_surfaces(sim_AB=0.65, sim_AC=0.8, sigma_A=0.225, sigma_B=0.08, alpha_ext=1.0)

    # Sweep to visualise the “optimal intermediate similarity” idea
    sweep_optimal_similarity(sim_AB_vals=np.linspace(0.6, 0.99, 40),
                             sim_AC=0.8, sigma_A=0.225, sigma_B=0.08, alpha_ext=1.0)
