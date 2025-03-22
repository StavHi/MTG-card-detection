from PIL import Image
from pathlib import Path
import torch
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import torchvision.transforms.functional as TF
import random
from torchvision.transforms import RandomPerspective
from typing import Tuple


class CardImage:
    def __init__(self, path: Path, debug: bool = False):
        self.path: Path = path
        self.debug: bool = debug

    def __load(self) -> Tuple[Image, Image]:
        im = Image.open(self.path)
        im = im.convert("RGBA")
        mask_im = TF.adjust_brightness(im, 0)
        return im, mask_im

    def __transform_to_tensor(self, im: Image, mask_im: Image) -> \
            Tuple[torch.Tensor, torch.Tensor]:
        transform = transforms.Compose([transforms.PILToTensor()])
        tensor_im = transform(im)
        mask_tensor_im = transform(mask_im)
        return tensor_im, mask_tensor_im

    def __change_perspective(self, tensor_im: torch.Tensor,
                             mask_tensor_im: torch.Tensor) -> \
            Tuple[torch.Tensor, torch.Tensor]:
        height = tensor_im.shape[1]
        width = tensor_im.shape[2]
        startpoints, endpoints = RandomPerspective.get_params(width, height,
                                                              0.5)
        perspective_im = TF.perspective(tensor_im, startpoints, endpoints)
        mask_perspective_im = TF.perspective(mask_tensor_im, startpoints,
                                             endpoints)
        if self.debug: 
            plt.imshow(perspective_im.permute(1, 2, 0))
            plt.show()
            plt.imshow(mask_perspective_im.permute(1, 2, 0))
            plt.show()
        return perspective_im, mask_perspective_im

    def __rotate(self, perspective_im: torch.Tensor, 
                 mask_perspective_im: torch.Tensor) ->\
            Tuple[torch.Tensor, torch.Tensor]:
        angle = random.randint(0, 360)
        rotated_im = TF.rotate(perspective_im, angle, expand=True)
        mask_rotated_im = TF.rotate(mask_perspective_im, angle, expand=True)
        if self.debug:
            plt.imshow(rotated_im.permute(1, 2, 0))
            plt.show()
            plt.imshow(mask_rotated_im.permute(1, 2, 0))
            plt.show()
        return rotated_im, mask_rotated_im

    def __add_padding(self, rotated_im:  torch.Tensor,
                      mask_rotated_im:  torch.Tensor) ->\
            Tuple[torch.Tensor, torch.Tensor]:
        random_paddding = [random.randint(0, 1000) for _ in range(4)]
        padded_im = TF.pad(rotated_im, random_paddding)
        mask_padded_im = TF.pad(mask_rotated_im, random_paddding)
        if self.debug:
            plt.imshow(padded_im.permute(1, 2, 0))
            plt.show()
            plt.imshow(mask_padded_im.permute(1, 2, 0))
            plt.show()
        return padded_im, mask_padded_im

    def __blurr(self, padded_im: torch.Tensor) -> torch.Tensor:
        kernel = [1, 2, 3, 4, 5]
        weights = (80, 120, 60, 50, 40)
        random_sigma = random.choices(kernel, weights, k=1)
        blurred_im = TF.gaussian_blur(padded_im, 11, random_sigma)
        if self.debug:
            plt.imshow(blurred_im.permute(1, 2, 0))
            plt.show()
        return blurred_im

    def __transform_to_pil(self, blurred_im: torch.Tensor) -> Image:
        pil_im = TF.to_pil_image(blurred_im)
        if self.debug:
            pil_im.show()
        return pil_im

    def __make_transparent_background(self, blurred_im: torch.Tensor,
                                      mask_padded_im: torch.Tensor) ->\
            torch.Tensor:
        mask_padded_im_clone = mask_padded_im.clone()
        mask_padded_im_clone[:3, :, :] = 255
        transparent_card = ((mask_padded_im_clone / 255) * blurred_im).byte()
        return transparent_card

    def run(self) -> Image:
        im, mask_im = self.__load()
        tensor_im, mask_tensor_im = self.__transform_to_tensor(im, mask_im)
        perspective_im, mask_perspective_im = self.__change_perspective(
            tensor_im, mask_tensor_im)
        rotated_im, mask_rotated_im = self.__rotate(perspective_im,
                                                    mask_perspective_im)
        padded_im, mask_padded_im = self.__add_padding(rotated_im,
                                                       mask_rotated_im)
        blurred_im = self.__blurr(padded_im)
        transparent_card = self.__make_transparent_background(blurred_im,
                                                              mask_padded_im)
        pil_im = self.__transform_to_pil(transparent_card)
        return pil_im


if __name__ == "__main__":
    first_card = CardImage(Path("card_image.png"), debug=True).run()
