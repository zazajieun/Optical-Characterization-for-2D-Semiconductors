
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any
import logging
from datetime import datetime
import json

class MatrixExporter:
    
    def __init__(self,
                 wavelengths: np.ndarray,
                 angles: np.ndarray,
                 output_dir: str = "./output"):
        
        self.wavelengths = wavelengths
        self.angles = angles
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.matrix = np.full((len(angles), len(wavelengths)), np.nan)

        self.metadata = {
            'creation_date':datetime.now().isoformat(),
            'n_angles': len(angles),
            'n_wavelengths':len(wavelengths),
            'angle_range': [float(angles[0]), float(angles[-1])],
            'wavelength_range': [float(wavelengths[0]), float(wavelengths[-1])],
            'angle_step': float(angles[1] -angles[0]) if len(angles) > 1 else 0.0,
            'wavelength_step': float(wavelengths[1] - wavelengths[0]) if len(wavelengths) > 1 else 0.0
        }

        self.logger = logging.getLogger(__name__)

    def add_spec(self, angle: float, spectrum: np.ndarray,
                     angle_idx: Optional[int] = None) -> None:
            
        if angle_idx is None: 
            angle_idx = np.argmin(np.abs(self.angles - angle))

        if len(spectrum) != len(self.wavelengths):
            raise ValueError(
                 f"Spectrum Length {len(spectrum)} does not match"
                 f"Wavelength {len(self.wavelengths)}"
             )
            
        self.matrix[angle_idx, :] = spectrum
        self.logger.debug(f"Added spectrum for angle {angle:.2f} (index {angle_idx})")

    def get_matrix(self) -> np.ndarray:

        return self.matrix.copy()
    
    def is_complete(self) -> bool:

        return not np.any(np.isnan(self.matrix))
    
    def get_completion_percentage(self) -> float:
        total_points = self.matrix.size
        valid_points = np.sum(~np.isnan(self.matrix))
        return (valid_points / total_points) * 100
    
    def export_numpy_binary(self, filename: str = "matrix.npy") -> Path:
        filepath = self.output_dir / filename
        np.save(filepath, self.matrix)
        self.logger.info(f"Exported Numpy Binary: {filepath} "
                         f"({filepath.stat().st_size / 1024:.1f} KB)")
        
        return filepath
    
    def export_ascii_text(self, filename: str = "matrix.txt",
                          include_axes: bool = True) -> Path:
        
        filepath = self.output_dir /filename
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("# Wavelength-Angle (λ-θ) Matrix\n")
            f.write(f"# Created: {self.metadata['creation_date']}\n")
            f.write(f"# Shape: {self.matrix.shape[0]} angles × {self.matrix.shape[1]} wavelengths\n")
            f.write(f"# Angle range: {self.angles[0]:.2f} to {self.angles[-1]:.2f} degrees\n")
            f.write(f"# Wavelength range: {self.wavelengths[0]:.2f} to {self.wavelengths[-1]:.2f} nm\n")
            f.write("#\n")

            if include_axes:
                f.write("# Angles (degrees):\n")
                f.write("# " + ", ".join([f"{a:.4f}" for a in self.angles]) + "\n")
                f.write("#\n")
                
                f.write("# Wavelengths (nm):\n")
                f.write("# " + ", ".join([f"{w:.4f}" for w in self.wavelengths]) + "\n")
                f.write("#\n")
            
            f.write("# Data matrix (rows = angles, columns = wavelengths):\n")
            f.write("# NaN indicates missing data\n")
            f.write("#\n")
            
            np.savetxt(f, self.matrix, fmt='%.6e', delimiter='\t')
        
        self.logger.info(f"Exported ASCII text: {filepath} "
                        f"({filepath.stat().st_size / 1024:.1f} KB)")
        return filepath
    
    def export_csv(self, filename: str = "matrix.csv",
                   include_headers: bool = True) -> Path:
        
        filepath = self.output_dir / filename
        
        with open(filepath, 'w', encoding='utf-8') as f:
            if include_headers:
                f.write("Angle(deg)")
                for wl in self.wavelengths:
                    f.write(f",{wl:.4f}")
                f.write("\n")
            
            for i, angle in enumerate(self.angles):
                f.write(f"{angle:.4f}")
                for value in self.matrix[i, :]:
                    if np.isnan(value):
                        f.write(",NaN")
                    else:
                        f.write(f",{value:.6e}")
                f.write("\n")
        
        self.logger.info(f"Exported CSV: {filepath} "
                        f"({filepath.stat().st_size / 1024:.1f} KB)")
        return filepath
    
    def export_with_axes(self, filename: str = "matrix_with_axes.npz") -> Path:
        filepath = self.output_dir / filename
        np.savez_compressed(
            filepath,
            matrix = self.matrix,
            wavelengths = self.wavelengths,
            angles = self.angles,
            metadata = json.dumps(self.metadata)
        )

        self.logger.info(f"Exported NPZ archive: {filepath}"
                         f"({filepath.stat().st_size / 1024:.1f} KB)")
        
        return filepath
    
    def export_metadata(self, filename: str = "metadata.json") -> Path:

        filepath = self.output_dir / filename
        
        metadata_extended = self.metadata.copy()
        metadata_extended['completion_percentage'] = float(self.get_completion_percentage())
        metadata_extended['total_data_points'] = int(self.matrix.size)
        metadata_extended['valid_data_points'] = int(np.sum(~np.isnan(self.matrix)))
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(metadata_extended, f, indent=2)
        
        self.logger.info(f"Exported metadata: {filepath}")
        return filepath
    
    def export_all_formats(self, prefix: str = "Spectrometer") -> Dict[str, Path]:
        self.logger.info("Exporting in all formats...")
        
        exports = {
            'numpy_binary': self.export_numpy_binary(f"{prefix}_matrix.npy"),
            'ascii_text': self.export_ascii_text(f"{prefix}_matrix.txt"),
            'csv': self.export_csv(f"{prefix}_matrix.csv"),
            'npz_archive': self.export_with_axes(f"{prefix}_complete.npz"),
            'metadata': self.export_metadata(f"{prefix}_metadata.json")
        }
        
        self.logger.info(f"All exports complete. Files in: {self.output_dir}")
        return exports
    
def load_matrix_npz(filepath: str) -> Dict[str, Any]:
        
        data = np.load(filepath, allow_pickle=True)
        result = {
            'matrix': data['matrix'],
            'wavelengths': data['wavelengths'],
            'angles': data['angles'],
            'metadata':json.loads(str(data['metadata']))
        }

        return result
    
def extract_matrix_from_visual(visual) -> np.ndarray:

        return visual.get_data_matrix()
    
def setup_matrix_logger(level=logging.INFO, log_file: Optional[str] = None) -> None:
        
        logger = logging.getLogger(__name__)
        logger.setLevel(level)
    
        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%H:%M:%S'
        )
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
        if log_file:
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
