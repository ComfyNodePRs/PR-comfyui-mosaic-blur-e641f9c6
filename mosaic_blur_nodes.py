import torch
import torch.nn.functional as F

class MosaicBlurNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mosaic_scale": ("INT", {
                    "default": 10,
                    "min": 0,
                    "max": 100,
                    "step": 1
                })
            },
            "optional": {
                "mask": ("MASK",)
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply_mosaic_blur"
    CATEGORY = "image/effects"

    def apply_mosaic_blur(self, image, mosaic_scale, mask=None):
        """
        Apply mosaic blur effect to an image

        Args:
            image: Input image tensor [B, H, W, C]
            mosaic_scale: Scale of mosaic effect (0-100), higher = more pixelated
            mask: Optional mask tensor [H, W] or [B, H, W]

        Returns:
            Blurred image tensor [B, H, W, C]
        """
        # If mosaic_scale is 0, return original image
        if mosaic_scale == 0:
            return (image,)

        batch_size, height, width, channels = image.shape
        device = image.device

        # Calculate the pixelation size based on mosaic_scale
        # Scale ranges from 1 (mosaic_scale=1) to max dimension/2 (mosaic_scale=100)
        max_dimension = max(height, width)
        pixel_size = max(1, int((mosaic_scale / 100.0) * (max_dimension / 4)))

        # Convert image from [B, H, W, C] to [B, C, H, W] for processing
        image_permuted = image.permute(0, 3, 1, 2)

        # Calculate new dimensions for downscaling
        new_height = max(1, height // pixel_size)
        new_width = max(1, width // pixel_size)

        # Downscale using average pooling
        downscaled = F.interpolate(
            image_permuted,
            size=(new_height, new_width),
            mode='area'
        )

        # Upscale back to original size using nearest neighbor
        mosaiced = F.interpolate(
            downscaled,
            size=(height, width),
            mode='nearest'
        )

        # Convert back to [B, H, W, C]
        mosaiced = mosaiced.permute(0, 2, 3, 1)

        # Apply mask if provided
        if mask is not None:
            # Normalize mask shape to [B, H, W, 1]
            if len(mask.shape) == 2:  # [H, W]
                mask = mask[None, :, :, None]
            elif len(mask.shape) == 3:  # [B, H, W]
                mask = mask[:, :, :, None]

            # Ensure mask matches batch size
            if mask.shape[0] == 1 and batch_size > 1:
                mask = mask.expand(batch_size, -1, -1, -1)

            # Resize mask if dimensions don't match
            if mask.shape[1] != height or mask.shape[2] != width:
                mask_permuted = mask.permute(0, 3, 1, 2)
                mask_permuted = F.interpolate(
                    mask_permuted,
                    size=(height, width),
                    mode='bilinear',
                    align_corners=False
                )
                mask = mask_permuted.permute(0, 2, 3, 1)

            # Blend original and mosaiced image based on mask
            # mask = 1.0 means use mosaiced, mask = 0.0 means use original
            output = image * (1.0 - mask) + mosaiced * mask
        else:
            output = mosaiced

        return (output,)
