"""Preview-only navigation in normalized source coordinates."""
import math

class PreviewView:
    def __init__(self):
        self.reset()

    def reset(self):
        self.zoom=1.0
        self.x=self.y=.5
        self.native_pixels=False

    def size(self,width,height,source_width,source_height):
        fit=min(width/max(source_width,1),height/max(source_height,1))
        return source_width*fit*self.zoom,source_height*fit*self.zoom

    def clamp(self,width,height,source_width,source_height):
        image_width,image_height=self.size(width,height,source_width,source_height)
        for key,viewport,image in (('x',width,image_width),('y',height,image_height)):
            margin=min(.5,viewport/max(2*image,1e-12))
            setattr(self,key,max(margin,min(1-margin,getattr(self,key))))

    def set_zoom(self,zoom,width,height,source_width,source_height,anchor=None):
        if not math.isfinite(zoom):raise ValueError('Invalid preview zoom.')
        self.native_pixels=False
        if anchor is None:anchor=(width/2,height/2)
        old_width,old_height=self.size(width,height,source_width,source_height)
        u=self.x+(anchor[0]-width/2)/max(old_width,1e-12)
        v=self.y+(anchor[1]-height/2)/max(old_height,1e-12)
        self.zoom=max(.05,min(64.,zoom))
        new_width,new_height=self.size(width,height,source_width,source_height)
        self.x=u-(anchor[0]-width/2)/max(new_width,1e-12)
        self.y=v-(anchor[1]-height/2)/max(new_height,1e-12)
        self.clamp(width,height,source_width,source_height)

    def pan(self,dx,dy,width,height,source_width,source_height):
        image_width,image_height=self.size(width,height,source_width,source_height)
        self.x-=dx/max(image_width,1e-12)
        self.y-=dy/max(image_height,1e-12)
        self.clamp(width,height,source_width,source_height)
