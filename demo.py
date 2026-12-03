"""Generate a small, synthetic two-tomogram example; no files are downloaded."""
import argparse
from pathlib import Path
import struct
import numpy as np


def write_mrc(path, array, voxel=(7.5, 7.5, 7.5), endian="<", axes=(1,2,3), extended=0):
    array = np.asarray(array, dtype=np.dtype(endian+"f4"))
    z,y,x = array.shape
    header = bytearray(1024)
    struct.pack_into(endian+"4i",header,0,x,y,z,2)
    dim = [0]*3
    for i, a in enumerate(axes):
        dim[a-1] = (x,y,z)[i]
    struct.pack_into(endian+"3i",header,28,*dim)
    struct.pack_into(endian+"3f",header,40,*(n*v for n,v in zip(dim,voxel)))
    struct.pack_into(endian+"3f",header,52,90,90,90)
    struct.pack_into(endian+"3i",header,64,*axes)
    struct.pack_into(endian+"3f",header,76,float(array.min()),float(array.max()),float(array.mean()))
    struct.pack_into(endian+"2i",header,88,1,extended)
    header[208:212] = b"MAP "
    header[212:216] = b"DD\x00\x00" if endian=="<" else b"\x11\x11\x00\x00"
    with Path(path).open("wb") as stream:
        stream.write(header)
        stream.write(bytes(extended))
        array.tofile(stream)


def generate(folder):
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    opt = """# Synthetic example for Particle Curator

data_optics

loop_
_rlnOpticsGroup #1
_rlnOpticsGroupName #2
_rlnTomoTiltSeriesPixelSize #3
1 demo 7.5

data_particles

loop_
_rlnTomoName #1
_rlnCenteredCoordinateXAngst #2
_rlnCenteredCoordinateYAngst #3
_rlnCenteredCoordinateZAngst #4
_rlnOpticsGroup #5
_rlnAngleRot #6
_rlnAngleTilt #7
_rlnAnglePsi #8
_rlnTomoParticleId #9
"""
    rng = np.random.default_rng(744)
    shape = (57,224,320)
    grid = np.ogrid[0:shape[0],0:shape[1],0:shape[2]]
    picked = [(96,84,28),(178,128,29),(225,74,31),(128,156,27)]
    for j,name in enumerate(("tomo_A","tomo_B")):
        vol = rng.normal(0,.27,shape).astype(np.float32)
        coords = [(x+8*j,y-6*j,z) for x,y,z in picked]
        missing = (247-32*j,148+16*j,28)
        for x,y,z in coords+[missing]:
            r = np.sqrt((grid[0]-z)**2 + (grid[1]-y)**2 + (grid[2]-x)**2)
            vol += -2.0*np.exp(-((r-7.5)/1.9)**2) + .8*np.exp(-r**2/13)
        vol -= .58 * np.exp(-((grid[1] - (58+17*np.sin(grid[2]/36)))/2.5)**2)
        write_mrc(folder/(name+".mrc"),vol)
        for i, (x,y,z) in enumerate(coords):
            cx,cy,cz = [(v-d/2)*7.5 for v,d in zip((x,y,z),shape[::-1])]
            opt += f"{name} {cx:g} {cy:g} {cz:g} 1 11 22 33 {j*10+i+1}\n"
    star = folder/"demo_particles.star"
    star.write_text(opt,encoding="utf-8")
    return star


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",nargs="?",default="demo_data")
    target = parser.parse_args().folder
    if Path(target).exists() and any(Path(target).iterdir()):
        parser.error("Choose a new or empty demo folder.")
    print(generate(target))
