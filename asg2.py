import numpy as np
from mpi4py import MPI
from PIL import Image
import sys
import time
import gc
import math
from numba import jit

@jit(nopython=True)
def compute_color_and_opacity(sub_data, step_size, color_keys, colors, opacity_keys, opacities):
    rows, cols, depth = sub_data.shape
    sub_image = np.zeros((rows, cols, 3), dtype=np.float32)
    sub_opacity = np.zeros((rows, cols), dtype=np.float32)
    early_ray_terminations = 0

    samples = np.arange(0.0, depth - 1, step_size)
    int_samples = np.array([int(value) for value in samples])
    alphas = samples - int_samples  

    for i in range(rows):
        for j in range(cols):
            for k in range(len(samples)):
                sample_point = samples[k]
                before_index = int_samples[k]
                alpha = alphas[k]

                sample_point_value = (1 - alpha) * sub_data[i, j, before_index] + alpha * sub_data[i, j, before_index + 1]

                # Compute color
                color_index = np.searchsorted(color_keys, sample_point_value) - 1
                if color_index >= len(color_keys) - 2:
                    color_index = len(color_keys) - 2
                color_alpha = (sample_point_value - color_keys[color_index]) / (color_keys[color_index + 1] - color_keys[color_index])
                color = (1 - color_alpha) * colors[color_index] + color_alpha * colors[color_index + 1]

                # Compute opacity
                opacity_index = np.searchsorted(opacity_keys, sample_point_value) - 1
                if opacity_index >= len(opacity_keys) - 2:
                    opacity_index = len(opacity_keys) - 2
                opa_alpha = (sample_point_value - opacity_keys[opacity_index]) / (opacity_keys[opacity_index + 1] - opacity_keys[opacity_index])
                opa = (1 - opa_alpha) * opacities[opacity_index] + opa_alpha * opacities[opacity_index + 1]

                # Accumulate color and opacity
                sub_image[i,j] += color * (1 - sub_opacity[i,j]) * opa
                sub_opacity[i,j] += (1 - sub_opacity[i][j]) * opa

                if sub_opacity[i][j] >= 1:
                    early_ray_terminations += 1
                    break

            

    return sub_image, sub_opacity, early_ray_terminations

def generate_sub_image(sub_data, step_size, color_dict, opacity_dict):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    color_keys = np.array(sorted(color_dict.keys()), dtype=np.float64)
    opacity_keys = np.array(sorted(opacity_dict.keys()), dtype=np.float64)
    colors = np.array([color_dict[k] for k in color_keys], dtype=np.float32)
    opacities = np.array([opacity_dict[k] for k in opacity_keys], dtype=np.float32)

    sub_image, sub_opacity, early_ray_terminations = compute_color_and_opacity(
        sub_data, step_size, color_keys, colors, opacity_keys, opacities
    )

    return np.ascontiguousarray(sub_image), sub_opacity, early_ray_terminations

def opacity_function(filename):
    opacity_dict = {}

    with open(filename, 'r') as file:
        lines = file.readlines()

    for i in range(0, len(lines), 2):
        key = lines[i].strip()
        key=float(key[:-1])
        value = lines[i + 1].strip()
        if value[-1]==",":
            opacity_dict[key] = float(value[:-1])
        else :
            opacity_dict[key]=float(value)

    return opacity_dict

def color_function(filename):
    color_dict = {}

    with open(filename, 'r') as file:
        lines = file.readlines()
    i = 0
    while i < len(lines):
        key = lines[i].strip() 
        key =float( key.rstrip(':')[:-1] )
   
        if i + 3 < len(lines):
            value = list(lines[i + 1:i + 4])
            value = list(map(str.strip, value))  

            for j in range(3):
                if value[j].endswith(","):
                    value[j] = float(value[j][:-1])
                else:
                    value[j]=float(value[j])

            color_dict[key] =value
            i += 4  
        else:
            break 

    return color_dict


def read_data(filename, z_dim, y_dim, x_dim):
    data = np.fromfile(filename, dtype=np.float32)
    data = data.reshape((z_dim, y_dim, x_dim))
    data=np.transpose(data, (2, 1, 0))
    return np.ascontiguousarray(data)
    

def divide_data_3d(x_dim,y_dim,z_dim, px, py, pz, rank):
    chunk_x = x_dim // px
    chunk_y = y_dim // py
    chunk_z = z_dim // pz
    proc_z = rank // (px * py)
    remainder = rank % (px * py)
    proc_y = remainder // px
    proc_x = remainder % px

    start_x, end_x = proc_x * chunk_x, (proc_x + 1) * chunk_x
    start_y, end_y = proc_y * chunk_y, (proc_y + 1) * chunk_y
    start_z, end_z = proc_z * chunk_z, (proc_z + 1) * chunk_z

    return start_x,end_x,start_y,end_y,start_z,end_z

def get_shape(x_dim,y_dim,z_dim, px, py, pz, rank,level,max_level,size):
    if level==max_level:
        s_x, e_x,s_y,e_y,s_z,e_z = divide_data_3d(x_dim,y_dim,z_dim,px,py,pz,rank)
        return (e_x-s_x,e_y-s_y,e_z-s_z)
    shapes=[]
    start=rank
    end=math.ceil(2**max_level/2**(level))+rank
    for i in range(start,end):
        if i>=2**max_level:
            continue
        s_x, e_x,s_y,e_y,s_z,e_z = divide_data_3d(x_dim,y_dim,z_dim,px,py,pz,i)
        shapes.append([e_x-s_x,e_y-s_y,e_z-s_z])
    return shapes

def main():
    complete_time=0
    

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    if rank==0:
        complete_time=time.time()

    filename = sys.argv[1]
    px = int(sys.argv[2])
    py = int(sys.argv[3])
    pz = int(sys.argv[4])
    step_size = float(sys.argv[5])
    opacity_TF = sys.argv[6]
    color_TF = sys.argv[7]

    x_dim = int(filename[7:11])
    y_dim = int(filename[12:16])
    z_dim = int(filename[17:20])

    START_OF_Xs = []
    END_OF_Xs = []
    START_OF_Ys = []
    END_OF_Ys = []
    START_OF_Zs = []
    END_OF_Zs = []

    d = math.floor(math.log2(size))
    curr_data = []
    res_data=[]

    op_dictionary = opacity_function(opacity_TF)
    color_dictionary = color_function(color_TF)

    max_time=-1


    communication_start_time=0
    total_communication_time=0

    if rank==0:
        comminication_start_time=time.time()

    for i in range(d+1):
        if rank % (2 ** (d - i)) == 0 and rank<2**d:
            if i == 0:
                whole_data = read_data(filename, z_dim, y_dim, x_dim)
                for j in range(size):
                    s_x, e_x, s_y, e_y, s_z, e_z = divide_data_3d(x_dim, y_dim, z_dim, px, py, pz, j)
                    START_OF_Xs.append(s_x)
                    END_OF_Xs.append(e_x)
                    START_OF_Ys.append(s_y)
                    END_OF_Ys.append(e_y)
                    START_OF_Zs.append(s_z)
                    END_OF_Zs.append(e_y)
                    process_data = np.ascontiguousarray(whole_data[s_x:e_x, s_y:e_y, s_z:e_z])
                    curr_data.append(process_data)
                    
                res_data=curr_data[2**d:]
                curr_data=curr_data[:2**d]
                whole_data = None
                gc.collect()
    
                if len(curr_data)==1:  #if only one process process is present
                    curr_data=curr_data[0]
                    continue

                r = rank + math.ceil(2**d / (2 ** (i + 1)))
                if r < 2**d:
                    for array in curr_data[math.ceil(2**d / (2 ** (i + 1))):]:
                        comm.Send(array.ravel(), dest=r)

                curr_data = curr_data[:math.ceil(2**d / (2 ** (i + 1)))]
                gc.collect()
            

            elif i == d and rank<2**d:
                receiving_shape = get_shape(x_dim, y_dim, z_dim, px, py, pz, rank, i, d, size)
                if rank % 2 == 0:
                    if type(curr_data)==type([]):
                        curr_data=curr_data[0]
                    break
                temp_data = np.zeros(receiving_shape, dtype=np.float32)
                source_rank = rank - 1
                comm.Recv(temp_data, source=source_rank)
                curr_data = temp_data
                gc.collect()
                break

            elif rank<2**d:
                if rank % (2 ** (d - i + 1)) != 0:
                    receiving_shapes = get_shape(x_dim, y_dim, z_dim, px, py, pz, rank, i, d, size)
                    curr_data = [np.zeros(shape, dtype=np.float32) for shape in receiving_shapes]
                    gc.collect()
                    source_rank = rank - math.ceil(2**d / (2**i))
                    requests = []
                    iterate=0
                    for iterate in range(len(receiving_shapes)):
                        comm.Recv(curr_data[iterate], source=source_rank)

                l = rank
                r = rank + math.ceil(2**d / (2 ** (i + 1)))
                if len(curr_data) == 1:
                    curr_data = curr_data[0]
                    gc.collect()
                    continue

                if r < 2**d:
                    if len(curr_data) == 2:
                        comm.Send(curr_data[1].ravel(), dest=r)
                        curr_data=curr_data[0]
                    else:
                        for array in curr_data[math.ceil(len(curr_data) / 2):]:
                            comm.Send(array.ravel(), dest=r)

                        curr_data = curr_data[:math.ceil(len(curr_data) / 2)]
                        gc.collect()
    
    if rank==0:
        for j in range(2**d,size):
            comm.Send(res_data[j-2**d],dest=j)
    if rank>=2**d:
        s_x,e_x,s_y,e_y,s_z,e_z=divide_data_3d(x_dim, y_dim, z_dim, px, py, pz, rank)
        curr_data=np.zeros((e_x-s_x,e_y-s_y,e_z-s_z),dtype=np.float32)
        comm.Recv(curr_data,source=0)

    if(rank==0):
        communcation_end_time=time.time()
        total_communication_time+=communcation_end_time-comminication_start_time
        print("Time taken to send data to all processes",communcation_end_time-comminication_start_time," secs",flush=True)

    computation_start_time=time.time()
    
    x, y, z = curr_data.shape
    rgba_image = np.zeros((x, y, 4), dtype=curr_data.dtype)
    sub_image,sub_opacity,early_ray_terminations=generate_sub_image(curr_data,step_size,color_dictionary,op_dictionary)
    rgba_image = np.dstack((sub_image, sub_opacity))
    computation_end_time=time.time()
    print("Computation time of process",rank,"is",computation_end_time-computation_start_time," secs",flush=True)

    max_time=computation_end_time-computation_start_time

    if rank==0:
        comminication_start_time=time.time()

    image_list=[]
    image_list.append(rgba_image)
    for i in range(d, -1, -1):
        if i == d and rank<2**d:
            if rank % 2 != 0:  
                comm.Send(rgba_image, dest=rank-1)
                comm.send(max_time,dest=rank-1)
                comm.send(early_ray_terminations,dest=rank-1)
                rgba_image = None
                image_list = None
                gc.collect()
        elif rank % (2 ** (d - i)) == 0 and rank<2**d:
            receiving_shapes = get_shape(x_dim, y_dim, z_dim, px, py, pz, rank, i, d, size)
            image_list_curr_len = len(image_list)
            source_rank = rank + math.ceil(2**d / (2 ** (i + 1)))

            for v in range(image_list_curr_len, len(receiving_shapes)):
                x,y,z=receiving_shapes[v]
                array = np.zeros((x,y,4), dtype=np.float32)
                comm.Recv(array, source=source_rank)
                image_list.append(array)
                
            received_time=0
            received_early_ray_terms=0
            received_time=comm.recv(source=source_rank)
            if received_time>max_time:
                max_time=received_time
            received_early_ray_terms=comm.recv(source=source_rank)
            early_ray_terminations+=received_early_ray_terms

            if i == 0:  
                break

            if rank % (2 ** (d - i+1)) != 0:
                destination_rank = rank - math.ceil(2**d/ (2 ** i))
                for array in image_list:
                    comm.Send(array, dest=destination_rank)
                comm.send(max_time,dest=destination_rank)
                comm.send(early_ray_terminations,dest=destination_rank)
                image_list = None
                gc.collect()
    
    if rank>=2**d:
        comm.Send(rgba_image,dest=0)

    if rank==0:
        for j in range(2**d,size):
            s_x,e_x,s_y,e_y,s_z,e_z=divide_data_3d(x_dim, y_dim, z_dim, px, py, pz, j)
            array=np.zeros((e_x-s_x,e_y-s_y,4),dtype='float32')
            comm.Recv(array,source=j)
            image_list.append(array)

        communication_end_time=time.time()
        total_communication_time+=communication_end_time-comminication_start_time
        print("Time taken for receiving from all processes is",communication_end_time-comminication_start_time," secs")
        final_ans1 = np.zeros((x_dim,y_dim,4))
        final_image=np.ascontiguousarray(final_ans1)
        final_ans1=None
        gc.collect()
        z_split_images = [np.zeros((x_dim, y_dim, 4), dtype=np.float32) for _ in range(pz)]
        LOCATION_OF_Z=sorted(list(set(START_OF_Zs)))
        for i in range(0,size):
            top_x=START_OF_Xs[i]
            bottom_x=END_OF_Xs[i] 
            left_y=START_OF_Ys[i]
            right_y=END_OF_Ys[i] 
            z_split_images[LOCATION_OF_Z.index(START_OF_Zs[i])][top_x:bottom_x,left_y:right_y] = image_list[i]

        for z_split in z_split_images:
            final_image[:, :, :3] += z_split[:, :, :3] * (1.0 - final_image[:, :, 3:4])
            final_image[:, :, 3] += z_split[:, :, 3] * (1.0 - final_image[:, :, 3])
        
        filename = f"{px}_{py}_{pz}.png"
        image = Image.fromarray((final_image * 255).astype(np.uint8), 'RGBA')
        image.save(filename)
        print(f"Final image saved as '{filename}'")
        print("Maximum time taken for computation",max_time," secs")
        print("Total communication time",total_communication_time," secs")
        print("Early ray terminations",early_ray_terminations)
        print("Total time taken",time.time()-complete_time," secs")

if __name__ == "__main__":
    main()
    