import numpy as np
from scipy.interpolate import CubicSpline

class EMDDecomposer:
    def __init__(self, max_imfs=5, sifting_iters=10, sd_threshold=0.25):
        """
        Custom EMD Implementation using Cubic Spline Interpolation.
        """
        self.max_imfs = max_imfs
        self.sifting_iters = sifting_iters
        self.sd_threshold = sd_threshold

    def _find_extrema(self, signal):
        """
        Find local maxima and local minima indices.
        """
        # Difference sign changes
        diff = np.diff(signal)
        # Pad differences to match original length
        diff_left = np.insert(diff, 0, 0.0)
        diff_right = np.append(diff, 0.0)
        
        # Maxima: sign changes from positive to negative
        maxima_mask = (diff_left > 0) & (diff_right < 0)
        # Minima: sign changes from negative to positive
        minima_mask = (diff_left < 0) & (diff_right > 0)
        
        max_idx = np.where(maxima_mask)[0]
        min_idx = np.where(minima_mask)[0]
        
        return max_idx, min_idx

    def _get_envelope(self, x, idx, signal):
        """
        Construct upper/lower envelope using Cubic Spline with boundary padding.
        """
        if len(idx) < 2:
            # Fallback if too few extrema
            return np.full_like(signal, np.mean(signal))
            
        # Add boundary points to prevent wild spline oscillations at the edges
        # We mirror the closest extrema to the boundaries
        idx_padded = np.zeros(len(idx) + 2, dtype=int)
        idx_padded[1:-1] = idx
        idx_padded[0] = 0
        idx_padded[-1] = len(signal) - 1
        
        val_padded = np.zeros(len(idx) + 2)
        val_padded[1:-1] = signal[idx]
        val_padded[0] = signal[idx[0]]
        val_padded[-1] = signal[idx[-1]]
        
        # Interpolate
        try:
            cs = CubicSpline(idx_padded, val_padded, bc_type='natural')
            envelope = cs(x)
        except Exception:
            # Linear fallback
            envelope = np.interp(x, idx_padded, val_padded)
            
        return envelope

    def decompose(self, signal):
        """
        Decompose signal into IMFs and a residue.
        Returns:
            imfs: list of numpy arrays
            residue: numpy array
        """
        h = np.copy(signal).astype(float)
        imfs = []
        x = np.arange(len(signal))
        
        for imf_idx in range(self.max_imfs):
            # Sifting process
            q = np.copy(h)
            for sift in range(self.sifting_iters):
                max_idx, min_idx = self._find_extrema(q)
                
                # If too few extrema, sifting cannot continue
                if len(max_idx) < 2 or len(min_idx) < 2:
                    break
                    
                upper_env = self._get_envelope(x, max_idx, q)
                lower_env = self._get_envelope(x, min_idx, q)
                mean_env = (upper_env + lower_env) / 2.0
                
                q_next = q - mean_env
                
                # Check SD stopping criterion
                sd = np.sum((q - q_next)**2) / (np.sum(q**2) + 1e-10)
                q = q_next
                
                if sd <= self.sd_threshold:
                    break
            
            # Save the IMF
            imfs.append(q)
            # Update residue
            h = h - q
            
            # Check if residue is monotonic/extrema check
            max_idx, min_idx = self._find_extrema(h)
            if len(max_idx) < 2 and len(min_idx) < 2:
                break
                
        return imfs, h

if __name__ == "__main__":
    # Test script for EMD
    print("Testing custom EMD Implementation...")
    t = np.linspace(0, 10, 1000)
    # Compound signal: high freq sine + low freq sine + trend
    signal = np.sin(2 * np.pi * 5 * t) + np.sin(2 * np.pi * 0.5 * t) + 0.5 * t
    
    decomposer = EMDDecomposer(max_imfs=3)
    imfs, residue = decomposer.decompose(signal)
    
    print(f"Signal decomposed into {len(imfs)} IMFs and 1 residue.")
    for i, imf in enumerate(imfs):
        print(f"  IMF {i+1} Std Dev: {np.std(imf):.4f}")
    print(f"  Residue Std Dev: {np.std(residue):.4f}")
