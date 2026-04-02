import numpy as np
import os
import logging

class DataExporter:
    def __init__(self, output_directory="scan_results", base_filename="sample_data"):
        self.output_dir = output_directory
        self.base_filename = base_filename
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
            logging.info(f"DataExporter initialized with output directory: {self.output_dir}")

    def save_raw_ascii(self, angle: float, wavelengths: np.ndarray, intensities: np.ndarray):
        filename = f"{self.base_filename}_angle_{angle:.2f}.txt"
        filepath = os.path.join(self.output_dir, filename)
        try:
            with open(filepath, 'w') as f:
                f.write("Wavelength(nm)\tIntensity\n")
                for wl, intensity in zip(wavelengths, intensities):
                    f.write(f"{wl:.2f}\t{intensity:.6e}\n")
            logging.info(f"Data saved to {filepath}")
        except Exception as e:
            logging.error(f"Failed to save data to {filepath}: {e}")
    