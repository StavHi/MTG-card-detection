from PIL import Image
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import torchvision.transforms.functional as TF
import random
from torchvision.transforms import RandomPerspective, Resize
from typing import Tuple
import cv2


DEBUG = False


def convert_segmentation_to_yolo_format(mask: torch.Tensor,
                                        class_id: int = 0) -> str:
    """
    Convert segmentation mask to YOLO format for segmentation task.

    Args:
    - image_width (int): Width of the image.
    - image_height (int): Height of the image.
    - mask (numpy array): Binary mask where the object is 1 and background is
                            0.
    - class_id (int): Class ID of the object.

    Returns:
    - yolo_format (str): YOLO formatted string with class ID and polygon
                        points.
    """
    image_width = mask.shape[1]
    image_height = mask.shape[0]
    # Find contours (polygonal boundaries of the object in the mask)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)

    # Get the box points (vertices of the rectangle)
    contours = [np.array(cv2.convexHull(contour))
                for contour in contours]
    
    contour_points_normalized = []

    for contour in contours:
        # Flatten the contour points into a single list
        contour_points = contour.flatten()

        # Normalize the points with respect to image dimensions
        contour_points_normalized = [
            (point[0] / image_width, point[1] / image_height)  # Normalize x, y
            for point in zip(contour_points[::2], contour_points[1::2])
        ]

    return f"{class_id} " + " ".join([f"{x} {y}" for x, y in
                                      contour_points_normalized])


class CardImage:
    def __init__(self, path: Path,
                 background_height: int = 1080,
                 background_width: int = 1920,
                 min_factor_resize: float = 0.75,
                 max_factor_resize: float = 1.25,
                 debug: bool = False):
        self.path: Path = path
        self.debug: bool = debug and DEBUG
        self.background_height: int = background_height
        self.background_width: int = background_width
        self.min_factor_resize: float = min_factor_resize
        self.max_factor_resize: float = max_factor_resize

    def __load(self) -> Tuple[Image.Image, Image.Image]:
        """
        Loads the image from self.path, also loads its matching mask.
        Returns the image and the mask.
        """
        im = Image.open(self.path)
        im = im.convert("RGBA")
        mask_im = TF.adjust_brightness(im, 0)
        return im, mask_im

    def __transform_to_tensor(self, im: Image, mask_im: Image) -> \
            Tuple[torch.Tensor, torch.Tensor]:
        """
        Converts the image and mask into Pytorch tensors.
        """
        transform = transforms.Compose([transforms.PILToTensor()])
        tensor_im = transform(im)
        mask_tensor_im = transform(mask_im)
        if self.debug:
            plt.imshow(tensor_im.permute(1, 2, 0))
            plt.show()
        return tensor_im, mask_tensor_im

    def __one(self, tensor_im: Image, mask_tensor_im: Image) -> \
            Tuple[torch.Tensor, torch.Tensor]:
        new_size = int(self.background_height /
                       tensor_im.shape[1] * tensor_im.shape[2])
        resize_transformation = Resize([self.background_height, new_size])
        resized_im = resize_transformation(tensor_im)
        mask_resized_im = resize_transformation(mask_tensor_im)
        if self.debug:
            plt.imshow(resized_im.permute(1, 2, 0))
            plt.show()
            plt.imshow(mask_resized_im.permute(1, 2, 0))
            plt.show()
        return resized_im, mask_resized_im

    def __resize(self, tensor_im: torch.Tensor,
                 mask_tensor_im: torch.Tensor) -> Tuple[torch.Tensor,
                                                        torch.Tensor]:
        """
        Resizes the image randomly.
        """
        if random.choice([True, False]):
            factor = random.uniform(1, self.max_factor_resize)
        else:
            factor = random.uniform(self.min_factor_resize, 1)
        resize_transformation = Resize(
            [int((tensor_im.shape[1] * factor) / 2),
             int((tensor_im.shape[2] * factor) / 2)])
        resized_im = resize_transformation(tensor_im)
        mask_resized_im = resize_transformation(mask_tensor_im)
        if self.debug:
            plt.imshow(resized_im.permute(1, 2, 0))
            plt.show()
            plt.imshow(mask_resized_im.permute(1, 2, 0))
            plt.show()
        return resized_im, mask_resized_im

    def __change_perspective(self, resized_im: torch.Tensor,
                             mask_resized_im: torch.Tensor) -> \
            Tuple[torch.Tensor, torch.Tensor]:
        """
        Change the card perspective randomly.
        """
        height = resized_im.shape[1]
        width = resized_im.shape[2]
        startpoints, endpoints = RandomPerspective.get_params(width, height,
                                                              0.5)
        perspective_im = TF.perspective(resized_im, startpoints, endpoints)
        mask_perspective_im = TF.perspective(mask_resized_im, startpoints,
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
        """
        Rotating randomly the card.
        """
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
        random_paddding = [
            random.randint(0, self.background_width - rotated_im.shape[2]),
            random.randint(0, self.background_height - rotated_im.shape[1])]
        random_paddding += [
            self.background_width - random_paddding[0] - rotated_im.shape[2],
            self.background_height - random_paddding[1] - rotated_im.shape[1]]
        padded_im = TF.pad(rotated_im, random_paddding)
        mask_padded_im = TF.pad(mask_rotated_im, random_paddding)
        if self.debug:
            plt.imshow(padded_im.permute(1, 2, 0))
            plt.show()
            plt.imshow(mask_padded_im.permute(1, 2, 0))
            plt.show()
        return padded_im, mask_padded_im

    def __blur(self, padded_im: torch.Tensor) -> torch.Tensor:
        """
        Doing randmly "motion blur" for better detection in videos.
        """
        kernel = [1, 2, 3, 4, 5]
        weights = (200, 120, 60, 50, 40)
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
        """
        Make the card's background part transparent based on its matching mask.
        """
        mask_padded_im_clone = mask_padded_im.clone()
        mask_padded_im_clone[:3, :, :] = 255
        transparent_card = ((mask_padded_im_clone / 255) * blurred_im).byte()
        return transparent_card

    def run(self) -> Tuple[Image.Image, str]:
        """
        Creates a random card for training the YOLO model.
        """
        im, mask_im = self.__load()
        tensor_im, mask_tensor_im = self.__transform_to_tensor(im, mask_im)
        # resized_im, mask_resized_im = self.__one(tensor_im, mask_tensor_im)
        resized_im, mask_resized_im = self.__resize(tensor_im, mask_tensor_im)
        perspective_im, mask_perspective_im = self.__change_perspective(
            resized_im, mask_resized_im)
        rotated_im, mask_rotated_im = self.__rotate(perspective_im,
                                                    mask_perspective_im)
        padded_im, mask_padded_im = self.__add_padding(rotated_im,
                                                       mask_rotated_im)
        blurred_im = self.__blur(padded_im)
        transparent_card = self.__make_transparent_background(blurred_im,
                                                              mask_padded_im)
        pil_im = self.__transform_to_pil(transparent_card)
        mask_grayscale = mask_padded_im[-1, :, :].numpy()
        return pil_im, convert_segmentation_to_yolo_format(mask_grayscale)


if __name__ == "__main__":
    card = random.choice(list(Path("card_images").glob("*")))
    first_card, yolo_str = CardImage(card, debug=True).run()
    print(yolo_str)
