import sys

with open("dynamic_swarm_clean.py", "r") as f:
    lines = f.readlines()

new_lines = []
in_main = False
found_sim = False

for i, l in enumerate(lines):
    if 'if __name__ == "__main__":' in l:
        in_main = True
    
    if in_main and 'sim = DynamicSwarm(' in l:
        found_sim = True
        
    if in_main and found_sim and 'fig, ax = plt.subplots(figsize=(16, 10))' in l:
        # Add the mode logic right before animation
        new_lines.append("    mode = 0  # 0: fast, 1: animation\n")
        new_lines.append("    \n")
        new_lines.append("    if mode == 0:\n")
        new_lines.append("        print('Running fast simulation (mode 0)...')\n")
        new_lines.append("        max_steps = 3000\n")
        new_lines.append("        for step in range(max_steps):\n")
        new_lines.append("            sim.step()\n")
        new_lines.append("            if step % 500 == 0:\n")
        new_lines.append("                print(f'  Step {step}: {sum(sim.goal_reached)}/{sim.N} goals reached, {len(sim.swarms)} swarms')\n")
        new_lines.append("            if all(sim.goal_reached):\n")
        new_lines.append("                print(f'  All goals reached at step {step}!')\n")
        new_lines.append("                break\n")
        new_lines.append("        print(f'[OK] Simulation complete! Joins:{sim.join_events} Leaves:{sim.leave_events}')\n")
        new_lines.append("    elif mode == 1:\n")
        new_lines.append("    " + l)
        continue

    # Indent everything between "fig, ax =" and "print(f"[OK] Measurements:"
    # Note: we need to track if we are inside the animation block
    if in_main and found_sim and "    fig, ax = plt.subplots(" in lines[i-1] if i>0 else False:
        pass # just to mark the start of the block conceptually

    # We will indent lines from 1059 to 1187. Let's use indices.
    if 1058 <= i <= 1187:
        if l.strip() == "":
            new_lines.append(l)
        else:
            new_lines.append("    " + l)
    else:
        new_lines.append(l)

with open("dynamic_swarm_clean.py", "w") as f:
    f.writelines(new_lines)
