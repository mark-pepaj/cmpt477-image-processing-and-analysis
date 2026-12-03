# import the Img class from Img.py which I designed
from Img import Img
#import numpy as np

def main():

    img = Img(img_path="DATA/hw7_images/Pepper.tif", mode="RGB")
    noisy_img = Img(img_path="DATA/hw7_images/Pepper_Impulse.tif", mode="RGB")
    
    # Rank Order EV Filering of Luminosity Channel
#    print("Y Channels")
#    filtered_img_Y1 = noisy_img.rgb2luma().rank_order_ER().luma2rgb()
#    img.rgb2luma().compare(noisy_img.rgb2luma(), stats=["RMSE", "PSNR"])
#    img.rgb2luma().compare(filtered_img_Y1.rgb2luma(), stats=["RMSE", "PSNR"])
##    filtered_img_Y1.show()
#    filtered_img_Y1.save("report/images/Pepper_Impulse_filtered_Y.png")

    # Rank Order EV Filering of R, G, B Channels
#    print("RGB Channels")
#    filtered_img_RGB1 = noisy_img.rank_order_ER()
#    img.compare(noisy_img, stats=["RMSE", "PSNR"])
#    img.compare(filtered_img_RGB1, stats=["RMSE", "PSNR"])
#    print("L")
#    img.rgb2luma().compare(noisy_img.rgb2luma(), stats=["RMSE", "PSNR"])
#    img.rgb2luma().compare(filtered_img_RGB1.rgb2luma(), stats=["RMSE", "PSNR"])
##    filtered_img_RGB1.show()
#    filtered_img_RGB1.save("report/images/Pepper_Impulse_filtered_RGB.png")


    # DRID Median Filtering of Luminosity Channel
    print("Y Channels")
    filtered_img_Y2 = noisy_img.rgb2luma().drid().luma2rgb()
    img.rgb2luma().compare(noisy_img.rgb2luma(), stats=["RMSE", "PSNR"])
    img.rgb2luma().compare(filtered_img_Y2.rgb2luma(), stats=["RMSE", "PSNR"])
    filtered_img_Y2.save("report/images/drid_Pepper_Impulse_filtered_Y.png")

    # DRID Median Filtering of R, G, and B Channels
#    print("RGB Channels")
#    filtered_img_RGB2 = noisy_img.drid()
#    img.compare(noisy_img, stats=["RMSE", "PSNR"])
#    img.compare(filtered_img_RGB2, stats=["RMSE", "PSNR"])
#    
#    print("Y")
#    img.rgb2luma().compare(noisy_img.rgb2luma(), stats=["RMSE", "PSNR"])
#    img.rgb2luma().compare(filtered_img_RGB2.rgb2luma(), stats=["RMSE", "PSNR"])


#    filtered_img_RGB2.save("report/images/drid_Pepper_Impulse_filtered_RGB.png")

    
    # Saturation Enhancement
#    img = Img(img_path="DATA/hw7_images/Temple_LowSaturationColor.tif", mode="RGB")
#    H, S, I = img.rgb2hsi().split_channels()
#    #S.histogram()
#    #S = S.equalize_histogram(new_min=0, new_max=90)
#    S = S.equalize_histogram(new_min=10, new_max=75)
#    enhanced_img = Img.combine_channels(H, S, I).hsi2rgb()
#    img.show()
#    enhanced_img.show()
#    enhanced_img.save("report/images/Temple_EnhancedSaturation2.png")



    # Hue Correction
#    img = Img(img_path="DATA/hw7_images/BaloonsDistortColor.tif", mode="RGB")
#    H, S, I = img.rgb2hsi().split_channels()
#    #H.stats()
#    #H.histogram()
#    #H.img += 0.085
#    H.img += 0.095
#    enhanced_img = Img.combine_channels(H, S, I).hsi2rgb()
#    enhanced_img.show()
#    enhanced_img.save("report/images/BaloonsCorrectedHue2.png")


    # Sobel Edge Detection
    #img = Img(img_path="DATA/hw7_images/Airplane-F16.tif", mode="RGB")
    #img.sobel(direction="horizontal", mode="frequency").save("report/images/Airplane-F16_RGB_h.png")
    #img.rgb2luma().sobel(direction="horizontal", mode="frequency").luma2rgb().save("report/images/Airplane-F16_Y_h.png")
    #img.sobel(direction="vertical", mode="frequency").save("report/images/Airplane-F16_RGB_v.png")
    #img.rgb2luma().sobel(direction="vertical", mode="frequency").luma2rgb().save("report/images/Airplane-F16_Y_v.png")


    # Unsharp Masking
#    img = Img(img_path="DATA/hw7_images/Airplane-F16.tif", mode="RGB")
#    img.rgb2luma().unsharp_mask(k=2.25, mode="frequency").luma2rgb().save("report/images/Airplane-F16_Y_sharp.png")
#    R, G, B = img.split_channels()
#    R = R.show()
#    G = G.show()
#    B = B.show()
#    R = R.unsharp_mask(k=1.35, mode="frequency")
#    G = G.unsharp_mask(k=1.35, mode="frequency")
#    B = B.unsharp_mask(k=1.2, mode="frequency")
#    img = Img.combine_channels(R, G, B)
#    img.save("report/images/Airplane-F16_RGB_sharp.png")






if __name__ == "__main__":
    main()
