import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, ArrowStyle
from matplotlib.patches import ConnectionPatch

# Create figure
fig, ax = plt.subplots(figsize=(14, 8))
ax.set_xlim(0, 14)
ax.set_ylim(0, 8)
ax.axis('off')

# Title
ax.text(7, 7.5, 'Dual-Stream DiT Framework for HE to mIHC Virtual Staining', ha='center', va='center', fontsize=14, fontweight='bold')

# Input
ax.add_patch(FancyBboxPatch((1, 5.5), 2, 1, boxstyle='round,pad=0.1', ec='blue', fc='lightblue', alpha=0.8))
ax.text(2, 6, 'HE Image\n(mIHC GT in Train)', ha='center', va='center', fontsize=10)

# Embed
ax.add_patch(FancyBboxPatch((4, 5.5), 2, 1, boxstyle='round,pad=0.1', ec='green', fc='lightgreen', alpha=0.8))
ax.text(5, 6, 'Patch Embed\n(HE Ref / mIHC Content)', ha='center', va='center', fontsize=10)

# Arrow from Input to Embed
ax.add_patch(ConnectionPatch((3, 6), (4, 6), 'data', 'data', arrowstyle='->', mutation_scale=20, fc='black'))

# Reference Stream
ax.add_patch(Rectangle((7, 6.5), 2, 1, ec='orange', fc='yellow', alpha=0.8))
ax.text(8, 7, 'Reference Stream\n(HE Domain)', ha='center', va='center', fontsize=10)

# Content Stream
ax.add_patch(Rectangle((7, 4.5), 2, 1, ec='orange', fc='orange', alpha=0.8))
ax.text(8, 5, 'Content Stream\n(mIHC Domain, Noisy)', ha='center', va='center', fontsize=10)

# Arrows from Embed to Streams
ax.add_patch(ConnectionPatch((6, 6.5), (7, 7), 'data', 'data', arrowstyle='->', mutation_scale=20, fc='black'))
ax.add_patch(ConnectionPatch((6, 5.5), (7, 5), 'data', 'data', arrowstyle='->', mutation_scale=20, fc='black'))

# Cross-Domain
ax.add_patch(FancyBboxPatch((10, 5.5), 2.5, 1, boxstyle='round,pad=0.1', ec='red', fc='pink', alpha=0.8))
ax.text(11.25, 6, 'Cross-Domain Blocks\n(Multi-Scale Fusion,\nDynamic Weights)', ha='center', va='center', fontsize=10)

# Arrows for Cross-Domain
ax.add_patch(ConnectionPatch((9, 7), (10, 6.5), 'data', 'data', arrowstyle='<->', mutation_scale=20, fc='red'))
ax.add_patch(ConnectionPatch((9, 5), (10, 5.5), 'data', 'data', arrowstyle='<->', mutation_scale=20, fc='red'))

# Diffusion
ax.add_patch(Rectangle((1, 3.5), 2, 1, ec='purple', fc='lavender', alpha=0.8))
ax.text(2, 4, 'Add Noise\n(to mIHC in Train)', ha='center', va='center', fontsize=10)
ax.add_patch(Rectangle((1, 2.5), 2, 1, ec='purple', fc='lavender', alpha=0.8))
ax.text(2, 3, 'DDIM Sampling\n(Inference from Noise)', ha='center', va='center', fontsize=10)

# Arrows to Diffusion (simplified)
ax.add_patch(ConnectionPatch((8, 4.5), (3, 4), 'data', 'data', arrowstyle='->', mutation_scale=20, fc='black', connectionstyle='arc3,rad=0.3'))

# Decoder
ax.add_patch(FancyBboxPatch((4, 2.5), 2, 1, boxstyle='round,pad=0.1', ec='gray', fc='lightgray', alpha=0.8))
ax.text(5, 3, 'Decoder\n(U-Net Upsample)', ha='center', va='center', fontsize=10)

# Arrow to Decoder
ax.add_patch(ConnectionPatch((3, 3.5), (4, 3), 'data', 'data', arrowstyle='->', mutation_scale=20, fc='black'))

# Output
ax.add_patch(FancyBboxPatch((7, 2.5), 2, 1, boxstyle='round,pad=0.1', ec='purple', fc='violet', alpha=0.8))
ax.text(8, 3, 'Generated mIHC', ha='center', va='center', fontsize=10)

# Arrow to Output
ax.add_patch(ConnectionPatch((6, 3), (7, 3), 'data', 'data', arrowstyle='->', mutation_scale=20, fc='black'))

# Losses
ax.add_patch(Rectangle((10, 2.5), 3, 1, ec='brown', fc='beige', alpha=0.8))
ax.text(11.5, 3, 'Losses: Diffusion MSE + L1\n+ Structure + Style', ha='center', va='center', fontsize=10)

# Note
ax.text(7, 1, 'Note: Train: Condition on HE, Denoise mIHC | Infer: Generate mIHC from Noise, Condition on HE', ha='center', va='center', fontsize=8, style='italic')

# Save figure
plt.savefig('framework_diagram.png', bbox_inches='tight')
plt.close()