import numpy as np
import bm3d
from Img import Img
from PIL import Image


def main():
    img = Img(img_path="../DATA/images/SailBoat.tif", mode="Y")


    #### bm3d, hard thresholding, no estimated sigma ####
    print("Gaussian Noise 0.2sigma")
    noisy_img = img.apply_noise(std_factor=0.2, noise="gaussian")
    sigma = 25
    filtered_img = Img(img=bm3d.bm3d(noisy_img.img, sigma_psd=sigma, stage_arg=bm3d.BM3DStages.HARD_THRESHOLDING), mode="Y")

    print("sigma=25; hard thresholding")
    noisy_img.compare(img, stats=["PSNR"])
    filtered_img.compare(img, stats=["PSNR"])
    filtered_img.save("report/images/filtered_g02_bm3d_HT.png")

    print("\nGaussian Noise 0.3sigma") 
    noisy_img = img.apply_noise(std_factor=0.3, noise="gaussian")
    filtered_img = Img(img=bm3d.bm3d(noisy_img.img, sigma_psd=sigma, stage_arg=bm3d.BM3DStages.HARD_THRESHOLDING), mode="Y")

    print("sigma=25; hard thresholding")
    noisy_img.compare(img, stats=["PSNR"])
    filtered_img.compare(img, stats=["PSNR"])
    filtered_img.save("report/images/filtered_g03_bm3d_HT.png")



    #### bm3d, all stages, no estimated sigma ####
    print("\nGaussian Noise 0.2sigma")
    sigma = 25
    noisy_img = img.apply_noise(std_factor=0.2, noise="gaussian")
    filtered_img = Img(img=bm3d.bm3d(noisy_img.img, sigma_psd=sigma, stage_arg=bm3d.BM3DStages.ALL_STAGES), mode="Y")

    print("sigma=25; all stages")
    noisy_img.compare(img, stats=["PSNR"])
    filtered_img.compare(img, stats=["PSNR"])
    filtered_img.save("report/images/filtered_g02_bm3d_ALL.png")

    print("\nGaussian Noise 0.3sigma")
    noisy_img = img.apply_noise(std_factor=0.3, noise="gaussian")
    filtered_img = Img(img=bm3d.bm3d(noisy_img.img, sigma_psd=sigma, stage_arg=bm3d.BM3DStages.ALL_STAGES), mode="Y")

    print("sigma=25; all stages")
    noisy_img.compare(img, stats=["PSNR"])
    filtered_img.compare(img, stats=["PSNR"])
    filtered_img.save("report/images/filtered_g03_bm3d_ALL.png")


    # bm3d, hard thresholding, estimated sigma
    print("\nGaussian Noise 0.2sigma")
    noisy_img = img.apply_noise(std_factor=0.2, noise="gaussian")
    filtered_img = noisy_img.rank_order_EV(EV_scaler=2.5)
    sigma = (noisy_img.img - filtered_img.img).std()

    filtered_img = Img(img=bm3d.bm3d(noisy_img.img, sigma_psd=sigma, stage_arg=bm3d.BM3DStages.HARD_THRESHOLDING), mode="Y")

    print(f"sigma={sigma}; hard thresholding")
    noisy_img.compare(img, stats=["PSNR"])
    filtered_img.compare(img, stats=["PSNR"])
    filtered_img.save("report/images/filtered_g02_bm3d_std_HT.png")

    print("\nGaussian Noise 0.3sigma")
    noisy_img = img.apply_noise(std_factor=0.3, noise="gaussian")
    filtered_img = noisy_img.rank_order_EV(EV_scaler=2.5)
    sigma = (noisy_img.img - filtered_img.img).std()
    filtered_img = Img(img=bm3d.bm3d(noisy_img.img, sigma_psd=sigma, stage_arg=bm3d.BM3DStages.HARD_THRESHOLDING), mode="Y")

    print(f"sigma={sigma}; all stages")
    noisy_img.compare(img, stats=["PSNR"])
    filtered_img.compare(img, stats=["PSNR"])
    filtered_img.save("report/images/filtered_g03_bm3d_std_HT.png")



    # bm3d, all stages, estimated sigma
    print("\nGaussian Noise 0.2sigma")
    noisy_img = img.apply_noise(std_factor=0.2, noise="gaussian")
    filtered_img = noisy_img.rank_order_EV(EV_scaler=2.5)
    sigma = (noisy_img.img - filtered_img.img).std()

    filtered_img = Img(img=bm3d.bm3d(noisy_img.img, sigma_psd=sigma, stage_arg=bm3d.BM3DStages.ALL_STAGES), mode="Y")

    print(f"sigma={sigma}; hard thresholding")
    noisy_img.compare(img, stats=["PSNR"])
    filtered_img.compare(img, stats=["PSNR"])
    filtered_img.save("report/images/filtered_g02_bm3d_std_ALL.png")

    print("Gaussian Noise 0.3sigma")
    noisy_img = img.apply_noise(std_factor=0.3, noise="gaussian")
    filtered_img = noisy_img.rank_order_EV(EV_scaler=2.5)
    sigma = (noisy_img.img - filtered_img.img).std()
    filtered_img = Img(img=bm3d.bm3d(noisy_img.img, sigma_psd=sigma, stage_arg=bm3d.BM3DStages.ALL_STAGES), mode="Y")

    print(f"sigma={sigma}; all stages")
    noisy_img.compare(img, stats=["PSNR"])
    filtered_img.compare(img, stats=["PSNR"])
    filtered_img.save("report/images/filtered_g03_bm3d_std_ALL.png")




    #### SPECKLE NOISE ####
    # bm3d, hard thresholding, no estimated sigma
    print("\nSpeckle Noise 0.05sigma")
    sigma = 25
    noisy_img = img.speckle_noise(std_factor=0.05)
    filtered_img = Img(img=bm3d.bm3d(noisy_img.img, sigma_psd=sigma, stage_arg=bm3d.BM3DStages.HARD_THRESHOLDING), mode="Y")
    
    print("sigma=25; hard thresholding")
    noisy_img.compare(img, stats=["PSNR"])
    filtered_img.compare(img, stats=["PSNR"])
    filtered_img.save("report/images/filtered_sp005_bm3d_HT.png")

    print("\nSpeckle Noise 0.1sigma")
    noisy_img = img.speckle_noise(std_factor=0.1)
    filtered_img = Img(img=bm3d.bm3d(noisy_img.img, sigma_psd=sigma, stage_arg=bm3d.BM3DStages.HARD_THRESHOLDING), mode="Y")

    print("sigma=25; hard thresholding")
    noisy_img.compare(img, stats=["PSNR"])
    filtered_img.compare(img, stats=["PSNR"])
    filtered_img.save("report/images/filtered_sp01_bm3d_HT.png")



   # bm3d, all stages, no estimated sigma
    print("\nSpeckle Noise 0.05sigma")
    sigma = 25
    noisy_img = img.speckle_noise(std_factor=0.05)

    filtered_img = Img(img=bm3d.bm3d(noisy_img.img, sigma_psd=sigma, stage_arg=bm3d.BM3DStages.ALL_STAGES), mode="Y")

    print("sigma=25; all stages")
    noisy_img.compare(img, stats=["PSNR"])
    filtered_img.compare(img, stats=["PSNR"])
    filtered_img.save("report/images/filtered_sp005_bm3d_ALL.png")

    print("\nSpeckle Noise 0.1sigma")
    noisy_img = img.speckle_noise(std_factor=0.1)
    filtered_img = Img(img=bm3d.bm3d(noisy_img.img, sigma_psd=sigma, stage_arg=bm3d.BM3DStages.ALL_STAGES), mode="Y")

    print("sigma=25; all stages")
    noisy_img.compare(img, stats=["PSNR"])
    filtered_img.compare(img, stats=["PSNR"])
    filtered_img.save("report/images/filtered_sp01_bm3d_ALL.png")


    # bm3d, hard thresholding, estimated sigma
    print("\nSpeckle Noise 0.05sigma")
    noisy_img = img.speckle_noise(std_factor=0.05)
    filtered_img = noisy_img.rank_order_EV(EV_scaler=2.5)
    sigma = (noisy_img.img - filtered_img.img).std()

    filtered_img = Img(img=bm3d.bm3d(noisy_img.img, sigma_psd=sigma, stage_arg=bm3d.BM3DStages.HARD_THRESHOLDING), mode="Y")

    print(f"sigma={sigma}; hard thresholding")
    noisy_img.compare(img, stats=["PSNR"])
    filtered_img.compare(img, stats=["PSNR"])
    filtered_img.save("report/images/filtered_sp005_bm3d_std_HT.png")

    print("\nSpeckle Noise 0.1sigma")
    noisy_img = img.speckle_noise(std_factor=0.1)
    filtered_img = noisy_img.rank_order_EV(EV_scaler=2.5)
    sigma = (noisy_img.img - filtered_img.img).std()
    filtered_img = Img(img=bm3d.bm3d(noisy_img.img, sigma_psd=sigma, stage_arg=bm3d.BM3DStages.HARD_THRESHOLDING), mode="Y")

    print(f"sigma={sigma}; all stages")
    noisy_img.compare(img, stats=["PSNR"])
    filtered_img.compare(img, stats=["PSNR"])
    filtered_img.save("report/images/filtered_sp01_bm3d_std_HT.png")


    print("\nSpeckle Noise 0.05sigma")
    noisy_img = img.speckle_noise(std_factor=0.05)
    filtered_img = noisy_img.rank_order_EV(EV_scaler=2.5)
    sigma = (noisy_img.img - filtered_img.img).std()

    filtered_img = Img(img=bm3d.bm3d(noisy_img.img, sigma_psd=sigma, stage_arg=bm3d.BM3DStages.ALL_STAGES), mode="Y")

    print(f"sigma={sigma}; hard thresholding")
    noisy_img.compare(img, stats=["PSNR"])
    filtered_img.compare(img, stats=["PSNR"])
    filtered_img.save("report/images/filtered_sp005_bm3d_std_ALL.png")

    print("\nSpeckle Noise 0.1sigma")
    noisy_img = img.speckle_noise(std_factor=0.1)
    filtered_img = noisy_img.rank_order_EV(EV_scaler=2.5)
    sigma = (noisy_img.img - filtered_img.img).std()
    filtered_img = Img(img=bm3d.bm3d(noisy_img.img, sigma_psd=sigma, stage_arg=bm3d.BM3DStages.ALL_STAGES), mode="Y")

    print(f"sigma={sigma}; all stages")
    noisy_img.compare(img, stats=["PSNR"])
    filtered_img.compare(img, stats=["PSNR"])
    filtered_img.save("report/images/filtered_sp01_bm3d_std_ALL.png")




    # filter with rank order ev
#    filtered_img = noisy_img.rank_order_EV(EV_scaler=2.5)
#    noisy_img.compare(img, stats=["PSNR"])
#    filtered_img.compare(img, stats=["PSNR"])

#    filtered_img.save("report/images/filtered_g02_rankorderev.png")
#    filtered_img.save("report/images/filtered_g03_rankorderev.png")


#    noisy_img = img.apply_noise(std_factor=0.2, noise="gaussian")
#    noisy_img = img.apply_noise(std_factor=0.3, noise="gaussian")
#    noisy_img = img.speckle_noise(std_factor=0.05)
#    noisy_img = img.speckle_noise(std_factor=0.1)


    # filtered with smart mean
#    W = np.array([
#        [1, 2, 1],
#        [2, 4, 2],
#        [1, 2, 1]
#        ]) / 16

    #noisy_img = img.apply_noise(std_factor=0.2, noise="gaussian")
    #noisy_img = img.apply_noise(std_factor=0.3, noise="gaussian")
    #noisy_img = img.speckle_noise(std_factor=0.1)
    #print("noisy img")
    #noisy_img.compare(img, stats=["PSNR"])

#    filtered_img = noisy_img.linear_convolution_with_window(W)
#    filtered_img.save("report/images/filtered_sp01_smartmean.png")
#    filtered_img = noisy_img.rank_order_EV(EV_scaler=2.5)
#    filtered_img.save("report/images/filtered_sp01_rankorder.png")

    #print("smart mean:")
    #filtered_img.compare(img, stats=["PSNR"])
    
    #print("rank order ev:")
    #filtered_img.compare(img, stats=["PSNR"])

#    sigma = (noisy_img.img - filtered_img.img).std()
#    print("bm3d 1 phase")
#    Img(img=bm3d.bm3d(noisy_img.img, sigma_psd=25, stage_arg=bm3d.BM3DStages.HARD_THRESHOLDING), mode="Y").compare(img, stats=["PSNR"])
#    print("bm3d 2 phase")
#    Img(img=bm3d.bm3d(noisy_img.img, sigma_psd=25, stage_arg=bm3d.BM3DStages.ALL_STAGES), mode="Y").compare(img, stats=["PSNR"])
#    print("bm3d 1 phase est sigma")
#    Img(img=bm3d.bm3d(noisy_img.img, sigma_psd=sigma, stage_arg=bm3d.BM3DStages.HARD_THRESHOLDING), mode="Y").compare(img, stats=["PSNR"])
#    print("bm3d 2 phase est sigma")
#    Img(img=bm3d.bm3d(noisy_img.img, sigma_psd=sigma, stage_arg=bm3d.BM3DStages.ALL_STAGES), mode="Y").compare(img, stats=["PSNR"])


    #filtered_img.save("report/images/filtered_g02_smartmean.png")
    

#    noisy_img = img.apply_noise(std_factor=0.3, noise="gaussian")
#    filtered_img = noisy_img.linear_convolution_with_window(W)
#    noisy_img.compare(img, stats=["PSNR"])
#    filtered_img.compare(img, stats=["PSNR"])
#    filtered_img.save("report/images/filtered_g03_smartmean.png")

#    noisy_img = img.speckle_noise(std_factor=0.05)
#    filtered_img = noisy_img.linear_convolution_with_window(W)
#    noisy_img.compare(img, stats=["PSNR"])
#    filtered_img.compare(img, stats=["PSNR"])
#    filtered_img.save("report/images/filtered_sp005_smartmean.png")

#    noisy_img = img.speckle_noise(std_factor=0.1)
#    filtered_img = noisy_img.linear_convolution_with_window(W)
#    noisy_img.compare(img, stats=["PSNR"])
#    filtered_img.compare(img, stats=["PSNR"])
#    filtered_img.save("report/images/filtered_sp01_smartmean.png")



if __name__ == "__main__":
    main()
