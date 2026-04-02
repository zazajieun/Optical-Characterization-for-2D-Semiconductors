
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.colorbar import ColorbarBase
import matplotlib.cm as cm
from typing import Optional, Tuple, List
import logging
from pathlib import Path
import time

class HeatmapVisualizer:
    def __init__(self,
                 wavelengths: np.ndarray,
                 angles: np.ndarray,
                 title: str = "Angle-Resolved Spectrometer",
                 colormap: str = 'viridis',
                 figsize: Tuple[int, int] = (12, 8),
                 interactive: bool = True):
        self.wavelengths = wavelengths
        self.angles = angles
        self.title = title
        self.colormap = colormap
        self.figsize = figsize
        self.interactive = interactive

        self.data_matrix = np.full((len(angles), len(wavelengths)), np.nan)
        #data matrix for angles x wavelengths

        self.fig = None
        self.axes_heatmap = None
        self.axes_spec = None
        self.axes_colorbar = None
        self.heatmap_img = None
        self.colorbar = None

        self.current_angle = 0
        self.acqu_complete = False

        self.logger = logging.getLogger(__name__)

        self.update_times = []

    def initialize_figure(self) -> None:
            self.logger.info("Creating Visualization Figure..")

            if self.interactive:
                plt.ion()
                #interactive mode
            self.fig = plt.figure(figsize=self.figsize)

            #create heatmap and color bar grid
            gs = self.fig.add_gridspec (2, 2,
                                        height_ratios=[3, 1],
                                        width_ratios=[20, 1],
                                        hspace = 0.3,
                                        wspace = 0.05)
            #heatmap axis
            self.axes_heatmap = self.fig.add_subplot(gs[0,0])
            self.axes_colorbar = self.fig.add_subplot(gs[0, 1])

            #spectrum axis
            self.axes_spec = self.fig.add_subplot(gs[1, :])

            self.heatmap_image = self.axes_heatmap.imshow(
                self.data_matrix,
                aspect='auto',
                origin='lower',
                cmap=self.colormap,
                extent=[self.wavelengths[0], self.wavelengths[-1],self.angles[0], self.angles[-1]],
                interpolation='nearest'
            )
            
            self.axes_heatmap.set_xlabel('Wavelength (nm)', fontsize=11)
            self.axes_heatmap.set_ylabel('Angle (degrees)', fontsize=11)
            self.axes_heatmap.set_title(self.title, fontsize=13, fontweight='bold')

            self.colorbar = plt.colorbar(self.heatmap_image, cax=self.axes_colorbar)
            self.colorbar.set_label('Intensity (counts)', fontsize=10)

            self.axes_spec.set_xlabel('Wavelength (nm)', fontsize=11)
            self.axes_spec.set_ylabel('Intensity (counts)', fontsize=11)
            self.axes_spec.set_title('Current Spectrum', fontsize=11)
            self.axes_spec.grid(True, alpha=0.3)

            #plt.tight_layout()

            if self.interactive:
                plt.pause(0.1)

            self.logger.info("Visualization Figure Created Successfully")

    def update_spec(self,
                        angle:float,
                        spectrum: np.ndarray,
                        angle_idx: Optional[int] = None) -> None:
           
            start_time = time.time()

            if angle_idx is None:
                angle_idx = np.argmin(np.abs(self.angles - angle))

            if len(spectrum) != len(self.wavelengths):
                self.logger.error(f"Spectrum Length {len(spectrum)} does not match "
                                  f"wavelengths {len(self.wavelengths)}")
                raise ValueError("Spectrum Length Mismatch")
            
            self.data_matrix[angle_idx, :] = spectrum
            self.current_angle_idx = angle_idx
            #update heat map
            self._update_heatmap()
            #update plot
            self._update_spectrum_plot(spectrum, angle)

            #refresh display
            if self.interactive:
                self.fig.canvas.draw_idle()
                self.fig.canvas.flush_events()
            
            elapsed = time.time() - start_time
            self.update_times.append(elapsed)

            self.logger.debug(f"Updated Visualization for angle {angle:.2f}"
                              f"(idx {angle_idx}) in {elapsed*1000:.1f} ms")
        
    def _update_heatmap(self) -> None:
            valid_data = self.data_matrix[~np.isnan(self.data_matrix)]

            if len(valid_data) > 0:
                vmin = np.percentile(valid_data, 1)
                vmax = np.percentile(valid_data, 99)

                self.heatmap_image.set_data(self.data_matrix)
                self.heatmap_image.set_clim(vmin=vmin, vmax=vmax)

                self.colorbar.update_normal(self.heatmap_image)

    def _update_spectrum_plot(self, spectrum: np.ndarray, angle: float) -> None:
            self.axes_spec.clear()

            self.axes_spec.plot(self.wavelengths, spectrum, 'b-', linewidth=1.5,
                             label=f'θ = {angle:.2f}°')
            self.axes_spec.set_xlabel('Wavelength (nm)', fontsize=11)
            self.axes_spec.set_ylabel('Intensity (counts)', fontsize=11)
            self.axes_spec.set_title('Current Spectrum', fontsize=11)
            self.axes_spec.grid(True, alpha=0.3)
            self.axes_spec.legend(loc='upper right')

            ymin, ymax = spectrum.min(), spectrum.max()
            margin = 0.1 * (ymax - ymin) if ymax > ymin else 0.1
            self.axes_spec.set_ylim(ymin - margin, ymax + margin)

    def mark_acqu_complete(self) -> None:
            self.acqu_complete = True
            self.axes_heatmap.set_title(f"{self.title} [Complete]",
                                        fontsize=13, fontweight='bold', color='green')
            if self.interactive:
                self.fig.canvas.draw_idle()
                self.fig.canvas.flush_events()

            self.logger.info("Acquisition marked as complete")

    def add_prog_indicator(self, current: int, total: int) -> None:
            
            progress = (current / total) * 100
            self.axes_heatmap.set_title(
                f"{self.title} - Progress: {current}/{total} ({progress:.1f}%)",
                fontsize=13, fontweight='bold'
            )

    def save_figure(self, 
                    filepath: str, 
                        dpi: int = 300, 
                        tight : bool = True)-> None:
            
        if self.fig is None:
            self.logger.error("No figure to save - call init_figure() first")
            return
            
        save_path = Path(filepath)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        self.logger.info(f"Saving figure to {filepath}...")

        if tight: 
            self.fig.savefig(filepath, dpi=dpi, bbox_inches='tight')
        else:
            self.fig.savefig(filepath, dpi=dpi)    

        self.logger.info(f"Figure saved successfully (DPI={dpi})")
        
    def plot_single_spec(self,
                             angle:float,
                             save_path: Optional[str] = None) -> None:
            angle_idx = np.argmin(np.abs(self.angles - angle))
            spectrum = self.data_matrix[angle_idx, :]

            if np.all(np.isnan(spectrum)):
                self.logger.warning(f"No Data available for angle {angle}")
                return
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(self.wavelengths, spectrum, 'b-', linewidth=2)
            ax.set_xlabel('Wavelength (nm)', fontsize=12)
            ax.set_ylabel('Intensity (counts)', fontsize=12)
            ax.set_title(f'Spectrum at 0 = {angle:.2f}', fontsize=14, fontweight='bold')
            ax.grid(True, alpha = 0.3)
            plt.tight_layout()
                
            if save_path:
                fig.savefig(save_path, dpi=300, bbox_inches='tight')
                self.logger.info(f"Single Spectrum saved to {save_path}")
            return fig
            
    def create_summary_fig(self,
                               selected_angles: Optional[List[float]] = None,
                               save_path: Optional[str] = None) -> None:
            
        if selected_angles is None:
                n_select = min(6, len(self.angles))
                indices = np.linspace(0, len(self.angles)-1, n_select, dtype = int)
                selected_angles = self.angles[indices]

        fig = plt.figure(figsize=(14,10))
        gs = fig.add_gridspec(2, 2, height_ratios=[2, 1], width_ratios=[20, 1],
                                  hspace=0.3, wspace=0.05)
            
             # Heatmap
        ax_heat = fig.add_subplot(gs[0, 0])
        ax_cbar = fig.add_subplot(gs[0, 1])
        
        valid_data = self.data_matrix[~np.isnan(self.data_matrix)]
        vmin = np.percentile(valid_data, 1) if len(valid_data) > 0 else 0
        vmax = np.percentile(valid_data, 99) if len(valid_data) > 0 else 1
        
        im = ax_heat.imshow(self.data_matrix, aspect='auto', origin='lower',
                           cmap=self.colormap,
                           extent=[self.wavelengths[0], self.wavelengths[-1],
                                  self.angles[0], self.angles[-1]],
                           vmin=vmin, vmax=vmax)
        ax_heat.set_xlabel('Wavelength (nm)', fontsize=11)
        ax_heat.set_ylabel('Angle (degrees)', fontsize=11)
        ax_heat.set_title(self.title, fontsize=13, fontweight='bold')
        
        plt.colorbar(im, cax=ax_cbar, label='Intensity (counts)')    

        axes_spec = fig.add_subplot(gs[1, :])
        colors = cm.rainbow(np.linspace(0, 1, len(selected_angles)))

        for angle, color in zip(selected_angles, colors):
            idx = np.argmin(np.abs(self.angles - angle))
            spectrum = self.data_matrix[idx, :]
            if not np.all(np.isnan(spectrum)):
                axes_spec.plot(self.wavelengths, spectrum, color=color, 
                           linewidth=1.5, label=f'{angle:.1f}°', alpha=0.8)
                
        axes_spec.set_xlabel('Wavelength (nm)', fontsize=11)
        axes_spec.set_ylabel('Intensity (counts)', fontsize=11)
        axes_spec.set_title('Selected Spectra', fontsize=11)
        axes_spec.legend(loc='upper right', ncol=3, fontsize=9)
        axes_spec.grid(True, alpha=0.3)

        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Summary figure saved to {save_path}")
            
        return fig
    
    def close(self) -> None:
        if self.fig is not None:
              plt.close(self.fig)
              self.logger.info("Visualization Closed")
        
        if self.update_times:
            avg_time = np.mean(self.update_times) * 1000
            max_time = np.max(self.update_times) * 1000 
            self.logger.info(f"Update Performance: avg={avg_time:.1f}ms, "
                             f"max={max_time:.1f}ms over {len(self.update_times)} updates")
            
    def get_data_matrix(self) -> np.ndarray:
         
         return self.data_matrix.copy()
    
    def __enter__(self):

        self.initialize_figure()
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):

        self.close()
        return False
    
def setup_visual_logger(level=logging.INFO, log_file: Optional[str] = None) -> None:
     logger = logging.getLogger(__name__)
     logger.setLevel(level)

     console_handler = logging.StreamHandler()
     console_handler.setLevel(level)
     formatter = logging.Formatter(
          '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%H:%M:%S')
     console_handler.setFormatter(formatter)
     logger.addHandler(console_handler)

     if log_file:
          file_handler = logging.FileHandler(log_file)
          file_handler.setLevel(level)
          file_handler.setFormatter(formatter)
          logger.addHandler(file_handler)

