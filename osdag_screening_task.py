import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.offline as pyo
from plotly.subplots import make_subplots
from node import nodes
from element import members

# Loading xarray dataset
ds = xr.open_dataset('screening_task.nc')#loading dataset

# TASK 1: 2D SFD and BMD for Central Longitudinal Girder
girder_elements = [15, 24, 33, 42, 51, 60, 69, 78, 83]

# Extracting data for central longitudinal girder

def extract_girder_data(element_list):
    positions = []
    bending_moments = []
    shear_forces = []
    
    cumulative_length = 0.0
    
    for ele_id in element_list:
        ele_data = ds.sel(Element=ele_id)
        start_node, end_node = members[ele_id]
        start_coords = nodes[start_node]
        end_coords = nodes[end_node]
        
        elem_length = abs(end_coords[0] - start_coords[0])
        mz_i = float(ele_data['forces'].sel(Component='Mz_i').values)
        mz_j = float(ele_data['forces'].sel(Component='Mz_j').values)
        vy_i = float(ele_data['forces'].sel(Component='Vy_i').values)
        vy_j = float(ele_data['forces'].sel(Component='Vy_j').values)

        if len(positions) == 0:
            positions.append(cumulative_length)
            bending_moments.append(mz_i)
            shear_forces.append(vy_i)

        cumulative_length += elem_length
        positions.append(cumulative_length)
        bending_moments.append(mz_j)
        shear_forces.append(vy_j)
    
    return np.array(positions), np.array(bending_moments), np.array(shear_forces)

#Extracting data for central girder
positions, bending_moments, shear_forces = extract_girder_data(girder_elements)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

# Bending Moment Diagram
ax1.plot(positions, bending_moments, 'b-', linewidth=2, marker='o', markersize=4)
ax1.fill_between(positions, 0, bending_moments, alpha=0.3, color='blue')
ax1.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
ax1.grid(True, alpha=0.3)
ax1.set_xlabel('Position along girder (m)', fontsize=12)
ax1.set_ylabel('Bending Moment Mz (kN·m)', fontsize=12)
ax1.set_title('Bending Moment Diagram (BMD) - Central Longitudinal Girder', fontsize=14, fontweight='bold')
ax1.legend(['Bending Moment'], loc='best')

# Shear Force Diagram
ax2.plot(positions, shear_forces, 'r-', linewidth=2, marker='o', markersize=4)
ax2.fill_between(positions, 0, shear_forces, alpha=0.3, color='red')
ax2.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
ax2.grid(True, alpha=0.3)
ax2.set_xlabel('Position along girder (m)', fontsize=12)
ax2.set_ylabel('Shear Force Vy (kN)', fontsize=12)
ax2.set_title('Shear Force Diagram (SFD) - Central Longitudinal Girder', fontsize=14, fontweight='bold')
ax2.legend(['Shear Force'], loc='best')

plt.tight_layout()
plt.show()

# TASK 2: 3D SFD and BMD for All Girders
# Defining all girders
girders = {
    'Girder 1': {'elements': [13, 22, 31, 40, 49, 58, 67, 76, 81], 
                 'nodes': [1, 11, 16, 21, 26, 31, 36, 41, 46, 6]},
    'Girder 2': {'elements': [14, 23, 32, 41, 50, 59, 68, 77, 82], 
                 'nodes': [2, 12, 17, 22, 27, 32, 37, 42, 47, 7]},
    'Girder 3': {'elements': [15, 24, 33, 42, 51, 60, 69, 78, 83], 
                 'nodes': [3, 13, 18, 23, 28, 33, 38, 43, 48, 8]},
    'Girder 4': {'elements': [16, 25, 34, 43, 52, 61, 70, 79, 84], 
                 'nodes': [4, 14, 19, 24, 29, 34, 39, 44, 49, 9]},
    'Girder 5': {'elements': [17, 26, 35, 44, 53, 62, 71, 80, 85], 
                 'nodes': [5, 15, 20, 25, 30, 35, 40, 45, 50, 10]}
}

def create_3d_diagram(girders_dict, diagram_type='BMD'):
    fig = go.Figure()
    # colors for the girders
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    for idx, (girder_name, girder_data) in enumerate(girders_dict.items()):
        element_list = girder_data['elements']
        node_list = girder_data['nodes']

        x_coords = []
        z_coords = []
        y_values = [] 
        
        for i, elem_id in enumerate(element_list):
            elem_data = ds.sel(Element=elem_id)
            start_node, end_node = members[elem_id]
     
            start_coords = nodes[start_node]
            end_coords = nodes[end_node]
            
            if diagram_type == 'BMD':
                val_i = float(elem_data['forces'].sel(Component='Mz_i').values)
                val_j = float(elem_data['forces'].sel(Component='Mz_j').values)
            else:  
                val_i = float(elem_data['forces'].sel(Component='Vy_i').values)
                val_j = float(elem_data['forces'].sel(Component='Vy_j').values)
            
            if i == 0:
                x_coords.append(start_coords[0])
                z_coords.append(start_coords[2])
                y_values.append(val_i)
            
            x_coords.append(end_coords[0])
            z_coords.append(end_coords[2])
            y_values.append(val_j)
        
        x_coords = np.array(x_coords)
        z_coords = np.array(z_coords)
        y_values = np.array(y_values)
        
        scale_factor = 0.5 if diagram_type == 'BMD' else 0.05
        
        fig.add_trace(go.Scatter3d(
            x=x_coords,
            y=np.zeros_like(x_coords),
            z=z_coords,
            mode='lines',
            line=dict(color='gray', width=3),
            name=f'{girder_name} axis',
            showlegend=(idx == 0),
            legendgroup='axis'
        ))
    
        fig.add_trace(go.Scatter3d(
            x=x_coords,
            y=y_values * scale_factor,
            z=z_coords,
            mode='lines+markers',
            line=dict(color=colors[idx], width=4),
            marker=dict(size=4),
            name=girder_name,
            showlegend=True
        ))
    
        for j in range(len(x_coords)):
            fig.add_trace(go.Scatter3d(
                x=[x_coords[j], x_coords[j]],
                y=[0, y_values[j] * scale_factor],
                z=[z_coords[j], z_coords[j]],
                mode='lines',
                line=dict(color=colors[idx], width=1, dash='dot'),
                showlegend=False,
                hoverinfo='skip'
            ))
    
    # Update layout
    title_text = '3D Bending Moment Diagram (BMD)' if diagram_type == 'BMD' else '3D Shear Force Diagram (SFD)'
    y_label = 'Bending Moment Mz (scaled)' if diagram_type == 'BMD' else 'Shear Force Vy (scaled)'
    
    fig.update_layout(
        title=dict(
            text=f'{title_text} - All Girders<br><sub>Bridge Grillage Model</sub>',
            x=0.5,
            xanchor='center',
            font=dict(size=18)
        ),
        scene=dict(
            xaxis_title='X - Longitudinal (m)',
            yaxis_title=y_label,
            zaxis_title='Z - Transverse (m)',
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.2)
            ),
            aspectmode='manual',
            aspectratio=dict(x=2, y=1, z=0.8)
        ),
        width=1200,
        height=800,
        showlegend=True,
        legend=dict(x=0.02, y=0.98)
    )
    
    return fig

# Generating 3D Bending Moment Diagram
fig_bmd_3d = create_3d_diagram(girders, diagram_type='BMD')
pyo.plot(fig_bmd_3d)
# fig_bmd_3d.show()

# Create 3D SFD
fig_sfd_3d = create_3d_diagram(girders, diagram_type='SFD')
pyo.plot(fig_sfd_3d)
# fig_sfd_3d.show()

