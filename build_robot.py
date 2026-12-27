"""Writes robot.xml. Edit the numbers here to match your hardware, then rerun."""

def joint(name, axis, lo, hi):
    return f'<joint name="{name}" axis="{axis}" range="{lo} {hi}"/>'

def link(length, mass, r=0.04):
    return f'<geom type="capsule" fromto="0 0 0 0 0 {-length}" size="{r}" mass="{mass}"/>'

def motor(mass, r=0.06, h=0.05):  # drum-shaped actuator, axis along y
    return f'<geom type="cylinder" size="{r} {h}" euler="90 0 0" mass="{mass}" rgba=".55 .55 .9 1"/>'

def arm(s, y):  # y = +1 left, -1 right
    return f'''
      <body name="{s}_upper_arm" pos="0 {0.23*y} 0.36">
        {joint(s+"_shoulder_pitch", "0 1 0", -180, 90)}
        {joint(s+"_shoulder_roll", "1 0 0", *((-15, 150) if y > 0 else (-150, 15)))}
        {joint(s+"_shoulder_yaw", "0 0 1", -90, 90)}
        {motor(1.2)} {link(0.28, 1.5)}
        <body name="{s}_forearm" pos="0 0 -0.28">
          {joint(s+"_elbow", "0 1 0", -140, 0)}
          {motor(0.8, 0.05)} {link(0.26, 1.0, 0.035)}
        </body>
      </body>'''

def leg(s, y):
    return f'''
    <body name="{s}_thigh" pos="0 {0.13*y} 0">
      {joint(s+"_hip_yaw", "0 0 1", -45, 45)}
      {joint(s+"_hip_roll", "1 0 0", *((-25, 45) if y > 0 else (-45, 25)))}
      {joint(s+"_hip_pitch", "0 1 0", -120, 30)}
      {motor(1.8, 0.07)} {link(0.40, 4.0, 0.055)}
      <body name="{s}_shin" pos="0 0 -0.40">
        {joint(s+"_knee", "0 1 0", 0, 140)}
        {motor(1.4)} {link(0.40, 2.5, 0.045)}
        <body name="{s}_foot" pos="0 0 -0.40">
          {joint(s+"_ankle_pitch", "0 1 0", -45, 45)}
          {joint(s+"_ankle_roll", "1 0 0", -25, 25)}
          <geom name="{s}_sole" type="box" size="0.12 0.06 0.02" pos="0.04 0 -0.05" mass="1.0" friction="1 0.02 0.001"/>
        </body>
      </body>
    </body>'''

# joint kind -> (stiffness kp, damping kv, torque limit Nm)
GAINS = {"waist": (300, 15, 150), "hip": (300, 12, 180), "knee": (300, 12, 220),
         "ankle": (120, 6, 90), "shoulder": (80, 4, 60), "elbow": (80, 4, 60)}
NAMES = ["waist_yaw", "waist_pitch"] + [f"{s}_{j}" for s in ("left", "right") for j in
         ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "hip_yaw",
          "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll")]

def actuator(n):
    kp, kv, t = next(v for k, v in GAINS.items() if k in n)
    return f'<position name="{n}" joint="{n}" kp="{kp}" kv="{kv}" forcerange="-{t} {t}"/>'

xml = f'''<mujoco model="sketch_humanoid">
  <compiler angle="degree" autolimits="true"/>
  <option timestep="0.005" integrator="implicitfast"/>
  <default><joint damping="1" armature="0.02"/><geom rgba=".7 .7 .75 1"/></default>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="0 0 0.1" rgba=".3 .35 .4 1"/>
    <body name="pelvis" pos="0 0 0.9">
      <freejoint name="root"/>
      <geom type="box" size="0.08 0.11 0.06" mass="6"/>
      <body name="waist" pos="0 0 0.10">
        {joint("waist_yaw", "0 0 1", -60, 60)}
        <geom type="cylinder" size="0.07 0.03" mass="1.5" rgba=".2 .4 .9 1"/>
        <body name="torso" pos="0 0 0.08">
          {joint("waist_pitch", "0 1 0", -30, 60)}
          {motor(1.5)}
          <geom type="box" size="0.09 0.14 0.16" pos="0 0 0.24" mass="14"/>
          <geom type="sphere" size="0.10" pos="0 0 0.54" mass="2.5"/>
          {arm("left", 1)}{arm("right", -1)}
        </body>
      </body>
      {leg("left", 1)}{leg("right", -1)}
    </body>
  </worldbody>
  <actuator>{"".join(actuator(n) for n in NAMES)}</actuator>
</mujoco>'''
open("robot.xml", "w").write(xml)
