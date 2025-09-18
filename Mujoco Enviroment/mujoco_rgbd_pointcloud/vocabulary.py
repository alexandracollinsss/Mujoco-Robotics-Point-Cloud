"""Open vocabulary parsing for natural language color terms."""

from matplotlib import colors as mcolors
from typing import Tuple


class OpenVocabularyParser:
    """Parser for converting natural language terms to color parameters."""
    
    COLOR_ALIASES = {
        "red": "red", "green": "lime", "blue": "blue", "yellow": "yellow",
        "cyan": "cyan", "magenta": "magenta", "orange": "orange", "purple": "purple",
        "pink": "pink", "white": "white", "black": "black", "gray": "gray", "grey": "gray",
    }
    
    @classmethod
    def parse_term(cls, term: str) -> Tuple[Tuple[float, float, float], float, float, float]:
        """Parse natural language term into color and segmentation parameters.
        
        Args:
            term: Natural language description (e.g., "green cylinder", "dark blue sphere")
            
        Returns:
            Tuple of (target_rgb, tolerance, min_saturation, min_value)
        """
        term_l = term.lower()
        
        # Default parameters
        tol = 0.12
        min_s = 0.10
        min_v = 0.05
        
        # Size/shape keywords adjust tolerance
        if any(w in term_l for w in ["small", "tiny"]):
            tol = 0.10
        if any(w in term_l for w in ["large", "big", "wide", "wider"]):
            tol = 0.18
        
        # Appearance modifiers
        if any(w in term_l for w in ["dark", "dim"]):
            min_v = 0.02
        if any(w in term_l for w in ["light", "pastel"]):
            min_s = 0.05
        if any(w in term_l for w in ["vivid", "saturated"]):
            min_s = max(min_s, 0.15)
        
        # Find color
        color_key = None
        for key in cls.COLOR_ALIASES:
            if key in term_l:
                color_key = cls.COLOR_ALIASES[key]
                break
        
        if color_key is None:
            # Fallback: try CSS4 color names
            for token in term_l.split():
                if token in mcolors.CSS4_COLORS:
                    color_key = token
                    break
        
        if color_key is None:
            # Default to green
            target_rgb = (0.1, 0.8, 0.1)
        else:
            rgb01 = mcolors.to_rgb(color_key)
            target_rgb = (float(rgb01[0]), float(rgb01[1]), float(rgb01[2]))
        
        return target_rgb, tol, min_s, min_v 