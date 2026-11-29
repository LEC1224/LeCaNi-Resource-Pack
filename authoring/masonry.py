"""Laid masonry based on the server's three-course cobble and vanilla two-course slate."""
from functools import lru_cache

import numpy as np
from PIL import Image

from materials import HERE, X, Y, close_edges, lum, moss_on, rgb, rgba, split_stones


STONE = {"stone_bricks", "cracked_stone_bricks", "mossy_stone_bricks"}
SLATE = {"deepslate_bricks", "cracked_deepslate_bricks"}
COBBLE = {"cobblestone", "mossy_cobblestone"}
MASONRY = STONE | SLATE | COBBLE


@lru_cache(None)
def swatch(index):
    sheet = Image.open(HERE/"masters/masonry/rough.png")
    x, y = (index%2)*76, (index//2)*40
    return rgb(sheet.crop((x,y,x+76,y+40)))


def course_map(cobble, slate=False):
    # The central two 16px source courses end around source rows 4 and 10.
    if cobble:
        cuts = (0,20,43,64)
        starts = ((0,32),(12,44),(21,55))
        drift = np.rint(1.15*np.sin(2*np.pi*X/64)+.63*np.sin(6*np.pi*X/64))
    else:
        cuts = (0,32,64)
        starts = ((0,),(32,))
        drift = np.rint(.75*np.sin(2*np.pi*X/64)) if slate else np.zeros_like(X)
    return cuts, starts, (Y-drift)%64


def dressed(kind, index, mat):
    cobble, slate = kind in COBBLE, kind in SLATE
    cuts, starts, level = course_map(cobble, slate)
    nominal = "cobblestone" if cobble else "deepslate_bricks" if slate else "stone_bricks"
    center = mat.tone(nominal)
    if slate:
        center = center + np.array([-1,0,3])
    mortar = center * (.52 if slate else .62)
    out = np.broadcast_to(mortar, (64,64,3)).copy()
    for row, (top,bottom) in enumerate(zip(cuts,cuts[1:])):
        joints = starts[row]
        for j, left in enumerate(joints):
            width = (joints[(j+1)%len(joints)]-left)%64 or 64
            height = bottom-top
            v = (level-top)%64
            wobble = np.rint(.85*np.sin(v*.24+row)) if cobble else 0
            u = (X-left-wobble)%64
            inside = (level>=top)&(level<bottom)&(u<width)
            which = (index+row*3+j)%4 + (0 if slate else 4)
            sample = swatch(which)
            sy = np.minimum(39,(v*40//height).astype(int))
            sx = np.minimum(75,(u*76//width).astype(int))
            if (index+row+j)%3==1:
                sx = 75-sx
            plane = lum(sample)[sy,sx]
            plane -= lum(sample).mean()
            if kind in STONE:
                original = Image.open(HERE/"masters/ashlar"/(str(2*index+row)+".png"))
                old = lum(rgb(original))
                plane = .55*plane+.60*(old[v.astype(int)%32,u.astype(int)%64]-old.mean())
            face = center + plane[:,:,None]*(.64 if slate else .72)
            face += ((row*7+j*3+index*5)%9)-4
            r = (6 if slate else 3 if cobble else 1) + ((j+row+index)%2)
            dx = np.minimum(u,width-1-u)
            dy = np.minimum(v,height-1-v)
            # Rounded shoulders are cut into the silhouette, including at wraparound corners.
            dist = np.minimum(np.minimum(dx,dy), (dx+dy-r)*.70)
            face += np.where((v<=2) & (dist>=1),8,0)[:,:,None]
            face += np.where((u<=2) & (dist>=1),5,0)[:,:,None]
            face -= np.where((v>=height-3)|(u>=width-2),9,0)[:,:,None]
            joint = np.clip((dist-.05)/(1.20 if slate else 1.05),0,1)
            joined = mortar*(1-joint[:,:,None])+face*joint[:,:,None]
            out[inside] = joined[inside]
    if kind.startswith("cracked"):
        out = split_stones(out,kind+str(index))
    if kind.startswith("mossy"):
        green = moss_on(out,kind+str(index),.8)
        out = .30*out+.70*green
    if cobble:
        out = close_edges(out)
    if index:
        anchor = rgb(dressed(kind,0,mat))
        border = np.minimum.reduce([X,Y,63-X,63-Y])
        weight = np.clip((border-2)/5,0,1)[:,:,None]
        out = anchor*(1-weight)+out*weight
    return rgba(out)
