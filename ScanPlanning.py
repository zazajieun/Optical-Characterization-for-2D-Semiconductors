import time
import numpy as np
import logging
import ctypes

class ScanPlanner:
    def __init__(self, start_angle: float, end_angle: float, step_size: float):
        self.start_angle = start_angle
        self.end_angle = end_angle
        self.step_size = step_size
        self.trajectory = self._generate_scan_array()
    def _generate_scan_array(self):
        if self.step_size <= 0: #Validation: check for step size
            logging.error("ScanPlanner ERROR: Step size must be positive.")
            raise ValueError("Step size must be > 0.")
        if self.start_angle > self.end_angle:
            logging.warning("ScanPlanner WARNING: Start angle is greater than end angle. Generating descending trajectory.")
            self.step_size = -abs(self.step_size)
        # Standard np.arange can sometimes drop the final endpoint due to floating point 
        # rounding at the decimal level. Adding a tiny fraction of the step size guarantees 
        # the final target angle is included in the scan matrix.
        epsilon = self.step_size * 0.01
        angles = np.arange(self.start_angle, self.end_angle + epsilon, self.step_size)  
        angles = np.round(angles, decimals=4) # Round to 4 decimal places to mitigate floating point issues 
        logging.info(f"Scan trajectory generated: {len(angles)} points from {self.start_angle}° to {self.end_angle}° with step size {self.step_size}°.")
        return angles
    def get_trajectory(self): #Returns the generated scan trajectory as a numpy array of angles.
        return self.trajectory
    def get_scan_points(self): #Returns the number of scan points in the trajectory.
        return len(self.trajectory)
    def get_scan_range(self): #Returns the total angular range of the scan.
        return self.end_angle - self.start_angle