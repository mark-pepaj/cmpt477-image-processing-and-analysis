import numpy as np
from PIL import Image
import math
import matplotlib.pyplot as plt

from methods.image_statistics import *
from methods.noise_generation_methods import *
from methods.noise_filtering_methods import *
from methods.sharpening_methods import *

# function to visualize the FFT of a filter
def visualize_filter_fft(W, pad_height=512, pad_width=512, save_path=None, silent=False):

    # transform the filter from spatial to frequency domain
    H = spatial_to_frequency(W)
    # take the log of the shifted magnitude spectrum
    log_magnitude = np.log1p(np.abs(np.fft.fftshift(H)))

    # 3D plot of the magnitude spectrum
    plt.style.use('dark_background')
    x = np.arange(H.shape[0])
    y = np.arange(H.shape[1])
    X, Y = np.meshgrid(y, x)

    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(projection="3d")
    surface = ax.plot_surface(X, Y, log_magnitude, cmap="viridis")

    if save_path:
        plt.savefig(save_path)
        plt.close()

    if not silent:
        plt.show() 
        plt.close()


# function to find frequencies greater than or less than a threshold
def find_frequency(W, pad_width=512, pad_height=512, threshold=1e-6, mode="greater"):
    # transform the filter to freqeuncy domain filter
    H = spatial_to_frequency(W)

    # look at the top left corner of the power spectrum
    magnitude = np.abs(H**2)[:int(pad_height/2), :int(pad_width/2)]
    #print(magnitude.shape)

    # loop through the magnitude spectrum
    for i in range(magnitude.shape[0]):
        for j in range(magnitude.shape[1]):
            # compare the magnitudes to the threshold
            # if the condition is met, then we can print the index and return
            if mode == "greater":
                if magnitude[i, j] > threshold:
                    print(f"magnitude{i, j} = {magnitude[i, j]}")
                    return
            elif mode == "smaller":
                if magnitude[i, j] < threshold:
                    print(f"magnitude{i, j} = {magnitude[i, j]}")
                    return
    return 


# this function zero pads the filter and returns its FFT
def spatial_to_frequency(W=None, pad_height=512, pad_width=512):
    w_size = W.shape[0]
    h = np.zeros((pad_height, pad_width))
    h[:w_size, :w_size] = W
    
    for _ in range(w_size//2):
        h = np.append(h, [h[0]], axis=0)
        h = np.delete(h, 0, axis=0)
        h = np.append(h, h[:, 0].reshape(-1, 1), axis=1)
        h = np.delete(h, 0, axis=1)

    H = np.fft.fft2(h)

    return H

# this function performs unsharp masking in the spatial and frequency domain
def unsharp_mask(img, window_size=3, k=1.5, mode="spatial"):
    # define the filter
    W = np.array([
        [-k/9, -k/9, -k/9],
        [-k/9, (k+1) - (k/9), -k/9],
        [-k/9, -k/9, -k/9]
        ])

    # linear convolution of the image and the filter
    if mode == "spatial":
        sharpened_img = linear_convolution_filter(img, W=W, mode="spatial")
    elif mode == "frequency":
        sharpened_img = linear_convolution_filter(img, W=W, mode="frequency")

    #return the rounded and clipped image castwd to uint8
    sharpened_img = np.clip(np.round(sharpened_img), 0, 255).astype(np.uint8)
    return sharpened_img


def main():
    img = np.asarray(Image.open("DATA/images/Lena_Y.tif"))

# smart mean filter
#    W = np.array([
#        [1, 2, 1],
#        [2, 4, 2],
#        [1, 2, 1]
#        ]) / 16 

# improved smart mean filter
#    W = np.array([
#        [1, 3, 1],
#        [3, 7, 3],
#        [1, 3, 1]
#        ]) / 23 

# here an image is corrupted with additive noise and then filtered. The noisy and filtered images are saved and the PSNR is calculated.
#    noisy_img = gaussian_noise(img, mean=get_mean(img), std=0.1*get_std(img))
#    Image.fromarray(noisy_img).save("noisy_Lena_Y.png")
#
#    spatial_filtered_img = linear_convolution_filter(noisy_img, W, mode="spatial")
#    imp_spatial_filtered_img = linear_convolution_filter(noisy_img, imp_W, mode="spatial")
#    Image.fromarray(spatial_filtered_img).save("spatial_filtered_Lena_Y.png")
#    Image.fromarray(imp_spatial_filtered_img).save("improved_spatial_filtered_Lena_Y.png")
#
#    frequency_filtered_img = linear_convolution_filter(noisy_img, W, mode="frequency")     
#    imp_frequency_filtered_img = linear_convolution_filter(noisy_img, imp_W, mode="frequency")     
#    Image.fromarray(frequency_filtered_img).save("frequency_filtered_Lena_Y.png")
#    Image.fromarray(imp_frequency_filtered_img).save("improved_frequency_filtered_Lena_Y.png")
#
#    print("noisy image vs clean image:")
#    compare_images(img, noisy_img, silent=False)
#
#    print("\nspatial domain filtering:")
#    compare_images(img, spatial_filtered_img, silent=False)
#
#    print("\nfrequency domain filtering:")                                                                
#    compare_images(img, frequency_filtered_img, silent=False)
#    
# find the frequency less than the threshold
#    find_frequency(W, threshold=1e-6, mode="less")
# visualize the FFT of the two filters and save them
#    visualize_filter_fft(W=W, pad_height=img.shape[0], pad_width=img.shape[1], save_path="smart_mean.png", silent=True)
#    visualize_filter_fft(W=W, pad_height=img.shape[0], pad_width=img.shape[1], save_path="improved_smart_mean.png", silent=True)




# laplacian1 upward
#    W1 = np.array([
#        [0, 1, 0],
#        [1, -4, 1],
#        [0, 1, 0]
#        ])

# laplacian2 upward
#    W2 = np.array([
#        [-1, -1, -1],
#        [-1, 8, -1],
#        [-1, -1, -1]
#        ])

# here edges are detected in the spatial and frequency domain using laplace 1 and 2 upward filters
#    spatial_laplace1_lena = linear_convolution_filter(img, W1, mode="spatial")
#    spatial_laplace2_lena = linear_convolution_filter(img, W2, mode="spatial")
#
#    frequency_laplace1_lena = linear_convolution_filter(img, W1, mode="frequency")
#    frequency_laplace2_lena = linear_convolution_filter(img, W2, mode="frequency")
#
#    Image.fromarray(spatial_laplace1_lena).save("spatial_laplace1upward_Lena_Y.png")
#    Image.fromarray(spatial_laplace2_lena).save("spatial_laplace2upward_Lena_Y.png")
#    Image.fromarray(frequency_laplace1_lena).save("frequency_laplace1upward_Lena_Y.png")
#    Image.fromarray(frequency_laplace2_lena).save("frequency_laplace2upward_Lena_Y.png")
    
# find the first frequency less than the threshold
#    find_frequency(W, threshold=1e-6, mode="less")
# the FFTs of both filters are visualized and saved
#    visualize_filter_fft(W, save_path="laplacian1upward.png", silent=False)
#    visualize_filter_fft(W, save_path="laplacian2upward.png", silent=False)


#   unsharp masking
    k = 1.5
    W = np.array([
        [-k/9, -k/9, -k/9],
        [-k/9, (k+1) - (k/9), -k/9],
        [-k/9, -k/9, -k/9]
        ])

# here the image is sharpened in the spatial and frequency domain using the unsharp masking filter
    Image.fromarray(unsharp_mask(img, window_size=3, k=1.5, mode="spatial")).save("spatial_unsharp_mask_Lena_Y.png")
    Image.fromarray(unsharp_mask(img, window_size=3, k=1.5, mode="frequency")).save("frequency_unsharp_mask_Lena_Y.png")

# frequencies greater than the threshold are found
    find_frequency(W, threshold=1.5, mode="greater")
# the fft of the filter is visualized and saved
    visualize_filter_fft(W, save_path="unsharp_masking.png", silent=False)


if __name__ == "__main__":
    main()
