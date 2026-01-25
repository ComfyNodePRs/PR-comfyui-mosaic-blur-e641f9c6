from .mosaic_blur_nodes import MosaicBlurNode

NODE_CLASS_MAPPINGS = {
    "MosaicBlur": MosaicBlurNode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MosaicBlur": "Mosaic Blur"
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
