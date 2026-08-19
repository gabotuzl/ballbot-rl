

import numpy as np


def motor_placement(Rw, Rb, Lm, Wm, alpha):
    """
    This aims to parametrize and place the motors in an adequate position in the chassis

    Will output height at which the motors will sit, based on the angle the motors will be in as well as all corresponding measurements
    """

    P = Lm + Wm / np.tan(alpha)         # Motor length + projected length of motor (the lower edge of the motor touches the pole)
    Q = P * np.tan(alpha)               # Segment from wheel center towards the ball center, without going through the pole

    d = Rb - (Q - Rw)                   # Segment from end of Q to center of ball
    b = np.sqrt(Q**2 + P**2)            # Segment from end of Q to start of P
    c = (Rb + Rw) / np.sin(alpha)       # Vertical segment from center of ball to top of trapezoid
    a = c * np.cos(alpha) - P           # 

    b_top_offset = Wm / np.sin(alpha)   # Vertical distance from the top of b where the motor will be touching the pole
    b_base_offset = d * np.cos(np.pi/2 - alpha) # Veritcal distance from the botom of the pole, where b starts
    pole_radius = a * np.sin(alpha)     # Radius of pole

    print("\n--- MOTOR PLACEMENT ---")
    print("Pole radius: ",pole_radius)
    print("b height: ", b)
    print("b_top_offset: ", b_top_offset)
    print("b_base_offset: ", b_base_offset)
    print("angle: ", np.rad2deg(alpha))

def optical_flow_sensor_placement(Rb, m, t, Ls, Rp, alpha):
    """
    This aims to parametrize and place the optical flow sensors in an adequate position in the chassis

    Will output height at which the flow sensors' mounts will emerge from the pole
    """


    z_top = (Rb + m + t) / np.sin(alpha)                            # Distance from center of ball to the intersection of the mount's axis
    Dp = (Rb + m + t) / np.tan(alpha) - Ls/2 - Rp/np.sin(alpha)     # Distance along the mount's axis from the edge of the pole to the start of the sensor
    z_offset = Rp / np.tan(alpha)                                   # Distance offset from the top part of Q to the beginning of the mount on the pole


    print("\n--- FLOW SENSOR PLACEMENT ---")
    print("Mount length: ", (Ls + Dp))
    print("z_top: ", z_top)
    print("z_offset: ", z_offset)
    print("Dp: ",Dp)
    print("Angle: ", np.rad2deg(alpha))

if __name__ == '__main__':


    Rw = 19.05  # Radius of wheels
    Rb = 32     # Radius of ball
    Lm = 38.7   # Length of motor + half the wheel width 
    Wm = 6      # Width of motor
    alpha = np.deg2rad(40)  # Angle at which the motor will sit (taken from vertical axis of pole)

    # For motor placement:
    motor_placement(Rw, Rb, Lm, Wm, alpha)

    Rb = 32     # Radius of ball
    m = 2.4     # Sensor lens distance
    Ls = 28     # Length of sensor
    Rp = 9.63   # Radius of pole
    t = 5.2     # Distance from bottom of sensor lens to top of sensor PCB
    alpha = np.deg2rad(35) # Angle for mount

    optical_flow_sensor_placement(Rb, m, t, Ls, Rp, alpha)

