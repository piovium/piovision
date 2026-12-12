#[cfg(feature = "decode")]
use std::path::Path;

use fast_image_resize::{
    PixelType, ResizeAlg, ResizeOptions, Resizer,
    images::{Image, ImageRef},
};
use serde_json::json;
#[cfg(feature = "decode")]
use zune_jpeg::{
    JpegDecoder,
    zune_core::{colorspace::ColorSpace as JpegColorSpace, options::DecoderOptions as JpegDecoderOptions},
};

use crate::error::DeckVisionError;

pub const MAX_IMAGE_DIM: usize = 16_384;
pub const MAX_IMAGE_PIXELS: u64 = 40_000_000;

#[derive(Debug, Clone)]
pub struct RgbImage {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl RgbImage {
    pub fn new(width: u32, height: u32, data: Vec<u8>) -> Self {
        debug_assert_eq!(data.len(), (width as usize) * (height as usize) * 3);
        Self {
            width,
            height,
            data,
        }
    }

    pub fn crop_rect(&self, x0: u32, y0: u32, x1: u32, y1: u32) -> Self {
        let x0 = x0.min(self.width);
        let x1 = x1.min(self.width);
        let y0 = y0.min(self.height);
        let y1 = y1.min(self.height);
        if x1 <= x0 || y1 <= y0 {
            return Self {
                width: 0,
                height: 0,
                data: Vec::new(),
            };
        }
        let cw = x1 - x0;
        let ch = y1 - y0;
        let src_stride = (self.width as usize) * 3;
        let dst_stride = (cw as usize) * 3;
        let mut out = vec![0u8; dst_stride * (ch as usize)];
        let start_col = (x0 as usize) * 3;
        for row in 0..(ch as usize) {
            let src_off = ((y0 as usize) + row) * src_stride + start_col;
            let dst_off = row * dst_stride;
            out[dst_off..dst_off + dst_stride]
                .copy_from_slice(&self.data[src_off..src_off + dst_stride]);
        }
        Self {
            width: cw,
            height: ch,
            data: out,
        }
    }
}

pub fn rgba_to_rgb(width: u32, height: u32, rgba: &[u8]) -> Result<RgbImage, DeckVisionError> {
    if width == 0 || height == 0 {
        return Err(DeckVisionError::new(
            "image_read_failed",
            "Input image dimensions must be positive.",
        ));
    }
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| DeckVisionError::new("image_read_failed", "Image dimensions overflow."))?;
    if (pixels as u64) > MAX_IMAGE_PIXELS
        || (width as usize) > MAX_IMAGE_DIM
        || (height as usize) > MAX_IMAGE_DIM
    {
        return Err(DeckVisionError::with_details(
            "image_read_failed",
            "Input image exceeds maximum supported dimensions.",
            json!({ "width": width, "height": height }),
        ));
    }
    let expected = pixels
        .checked_mul(4)
        .ok_or_else(|| DeckVisionError::new("image_read_failed", "Image dimensions overflow."))?;
    if rgba.len() != expected {
        return Err(DeckVisionError::with_details(
            "image_read_failed",
            "RGBA pixel buffer length does not match dimensions.",
            json!({ "expected": expected, "actual": rgba.len() }),
        ));
    }
    let mut rgb = vec![0u8; pixels * 3];
    for (src, dst) in rgba.as_chunks::<4>().0.iter().zip(rgb.as_chunks_mut::<3>().0.iter_mut()) {
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
    }
    Ok(RgbImage::new(width, height, rgb))
}

#[cfg(feature = "decode")]
fn check_image_bounds(w: usize, h: usize) -> Result<(), DeckVisionError> {
    if w == 0 || h == 0 || w > MAX_IMAGE_DIM || h > MAX_IMAGE_DIM {
        return Err(DeckVisionError::with_details(
            "image_read_failed",
            "Input image exceeds maximum supported dimensions.",
            json!({ "width": w, "height": h }),
        ));
    }
    let pixels = (w as u64).saturating_mul(h as u64);
    if pixels > MAX_IMAGE_PIXELS {
        return Err(DeckVisionError::with_details(
            "image_read_failed",
            "Input image exceeds maximum supported pixel count.",
            json!({ "width": w, "height": h, "pixels": pixels }),
        ));
    }
    Ok(())
}

#[cfg(feature = "decode")]
pub fn load_image_file(path: &Path) -> Result<RgbImage, DeckVisionError> {
    if !path.exists() {
        return Err(DeckVisionError::with_details(
            "image_not_found",
            "Input image does not exist.",
            json!({ "path": path.to_string_lossy() }),
        ));
    }
    let bytes = std::fs::read(path).map_err(|e| {
        DeckVisionError::with_details(
            "image_read_failed",
            "Input image could not be read as an image.",
            json!({ "path": path.to_string_lossy(), "cause": e.to_string() }),
        )
    })?;
    decode_image_bytes(&bytes)
}

#[cfg(feature = "decode")]
pub fn decode_image_bytes(bytes: &[u8]) -> Result<RgbImage, DeckVisionError> {
    if bytes.is_empty() {
        return Err(DeckVisionError::new(
            "image_read_failed",
            "Input image could not be read as an image.",
        ));
    }

    // Fast path for JPEG via zune-jpeg (SIMD IDCT & YCbCr->RGB).
    if bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF {
        let orientation = parse_jpeg_exif_orientation(bytes).unwrap_or(1);
        let options = JpegDecoderOptions::default()
            .jpeg_set_out_colorspace(JpegColorSpace::RGB)
            .set_max_width(MAX_IMAGE_DIM)
            .set_max_height(MAX_IMAGE_DIM);
        let mut decoder = JpegDecoder::new_with_options(std::io::Cursor::new(bytes), options);
        if decoder.decode_headers().is_ok()
            && let Some((w, h)) = decoder.dimensions()
        {
            check_image_bounds(w, h)?;
            if let Ok(pixels) = decoder.decode() {
                let expected_len = w * h * 3;
                if pixels.len() == expected_len {
                    let img = RgbImage::new(w as u32, h as u32, pixels);
                    return Ok(apply_exif_orientation(img, orientation));
                }
            }
        }
    }

    // Fallback (and PNG / WebP / BMP / exotic JPEG).
    let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| {
            DeckVisionError::with_details(
                "image_read_failed",
                "Input image could not be read as an image.",
                json!({ "cause": e.to_string() }),
            )
        })?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_DIM as u32);
    limits.max_image_height = Some(MAX_IMAGE_DIM as u32);
    limits.max_alloc = Some(MAX_IMAGE_PIXELS * 4);
    reader.limits(limits.clone());

    let (w, h) = reader.into_dimensions().map_err(|e| {
        DeckVisionError::with_details(
            "image_read_failed",
            "Input image could not be read as an image.",
            json!({ "cause": e.to_string() }),
        )
    })?;
    check_image_bounds(w as usize, h as usize)?;

    let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| {
            DeckVisionError::with_details(
                "image_read_failed",
                "Input image could not be read as an image.",
                json!({ "cause": e.to_string() }),
            )
        })?;
    reader.limits(limits);

    let dyn_img = reader.decode().map_err(|e| {
        DeckVisionError::with_details(
            "image_read_failed",
            "Input image could not be read as an image.",
            json!({ "cause": e.to_string() }),
        )
    })?;
    let orientation = if bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        parse_jpeg_exif_orientation(bytes).unwrap_or(1)
    } else {
        1
    };
    let rgb = dyn_img.into_rgb8();
    let img = RgbImage::new(rgb.width(), rgb.height(), rgb.into_raw());
    Ok(apply_exif_orientation(img, orientation))
}

#[cfg(feature = "decode")]
pub fn encode_png_bytes(img: &RgbImage) -> Vec<u8> {
    use image::ImageEncoder;
    let mut out = Vec::new();
    let encoder = image::codecs::png::PngEncoder::new(&mut out);
    encoder
        .write_image(&img.data, img.width, img.height, image::ExtendedColorType::Rgb8)
        .expect("png encode succeeds");
    out
}

#[cfg(feature = "decode")]
pub fn encode_jpeg_bytes(img: &RgbImage, quality: u8) -> Result<Vec<u8>, DeckVisionError> {
    use image::ImageEncoder;
    let mut out = Vec::new();
    let encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality);
    encoder
        .write_image(&img.data, img.width, img.height, image::ExtendedColorType::Rgb8)
        .map_err(|e| {
            DeckVisionError::with_details(
                "asset_cache_invalid",
                "Failed to encode JPEG template atlas.",
                json!({ "cause": e.to_string() }),
            )
        })?;
    Ok(out)
}

pub fn resize_rgb_into(
    resizer: &mut Resizer,
    src: &RgbImage,
    dst_size: (u32, u32),
    dst: &mut [u8],
    alg: ResizeAlg,
) {
    let (dst_w, dst_h) = dst_size;
    debug_assert_eq!(src.data.len(), (src.width as usize) * (src.height as usize) * 3);
    debug_assert_eq!(dst.len(), (dst_w as usize) * (dst_h as usize) * 3);
    if src.width == dst_w && src.height == dst_h {
        dst.copy_from_slice(&src.data);
        return;
    }
    let src_img =
        ImageRef::new(src.width, src.height, &src.data, PixelType::U8x3).expect("valid src image");
    let mut dst_img =
        Image::from_slice_u8(dst_w, dst_h, dst, PixelType::U8x3).expect("valid dst image");
    let options = ResizeOptions::new().resize_alg(alg);
    resizer
        .resize(&src_img, &mut dst_img, &options)
        .expect("resize succeeds");
}

pub fn resize_rgb_cropped_into(
    resizer: &mut Resizer,
    src: &RgbImage,
    crop: (u32, u32, u32, u32),
    dst_size: (u32, u32),
    dst: &mut [u8],
    alg: ResizeAlg,
) {
    let (crop_x, crop_y, crop_w, crop_h) = crop;
    let (dst_w, dst_h) = dst_size;
    debug_assert_eq!(dst.len(), (dst_w as usize) * (dst_h as usize) * 3);
    let src_img =
        ImageRef::new(src.width, src.height, &src.data, PixelType::U8x3).expect("valid src image");
    let mut dst_img =
        Image::from_slice_u8(dst_w, dst_h, dst, PixelType::U8x3).expect("valid dst image");
    let options = ResizeOptions::new()
        .resize_alg(alg)
        .crop(crop_x as f64, crop_y as f64, crop_w as f64, crop_h as f64);
    resizer
        .resize(&src_img, &mut dst_img, &options)
        .expect("cropped resize succeeds");
}

pub fn resize_rgb(src: &RgbImage, dst_w: u32, dst_h: u32, alg: ResizeAlg) -> RgbImage {
    let mut resizer = Resizer::new();
    let mut out = vec![0u8; (dst_w as usize) * (dst_h as usize) * 3];
    resize_rgb_into(&mut resizer, src, (dst_w, dst_h), &mut out, alg);
    RgbImage::new(dst_w, dst_h, out)
}

#[inline]
pub fn rgb_to_gray_bt601(rgb: &[u8], out: &mut [u8]) {
    debug_assert_eq!(rgb.len(), out.len() * 3);
    for (px, dst) in rgb.as_chunks::<3>().0.iter().zip(out.iter_mut()) {
        // Integer approximation matching OpenCV BT.601 RGB->Gray:
        // (77*R + 150*G + 29*B + 128) >> 8
        let r = px[0] as u32;
        let g = px[1] as u32;
        let b = px[2] as u32;
        *dst = ((77 * r + 150 * g + 29 * b + 128) >> 8) as u8;
    }
}

#[cfg(feature = "decode")]
fn parse_jpeg_exif_orientation(bytes: &[u8]) -> Option<u16> {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return None;
    }
    let mut pos = 2usize;
    while pos + 4 <= bytes.len() {
        if bytes[pos] != 0xFF {
            break;
        }
        let marker = bytes[pos + 1];
        pos += 2;
        if marker == 0xD9 || marker == 0xDA {
            break;
        }
        if marker == 0x00 || (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
            continue;
        }
        if pos + 2 > bytes.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > bytes.len() {
            break;
        }
        if marker == 0xE1 && seg_len >= 16 {
            let seg = &bytes[pos + 2..pos + seg_len];
            if seg.starts_with(b"Exif\0\0") {
                return parse_tiff_orientation(&seg[6..]);
            }
        }
        pos += seg_len;
    }
    None
}

#[cfg(feature = "decode")]
fn parse_tiff_orientation(tiff: &[u8]) -> Option<u16> {
    if tiff.len() < 8 {
        return None;
    }
    let le = match &tiff[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let read_u16 = |off: usize| -> Option<u16> {
        let slice = tiff.get(off..off + 2)?;
        Some(if le {
            u16::from_le_bytes([slice[0], slice[1]])
        } else {
            u16::from_be_bytes([slice[0], slice[1]])
        })
    };
    let read_u32 = |off: usize| -> Option<u32> {
        let slice = tiff.get(off..off + 4)?;
        Some(if le {
            u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]])
        } else {
            u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]])
        })
    };
    if read_u16(2)? != 42 {
        return None;
    }
    let ifd_offset = read_u32(4)? as usize;
    let count = read_u16(ifd_offset)? as usize;
    let entries_start = ifd_offset + 2;
    for i in 0..count {
        let entry = entries_start + i * 12;
        let tag = read_u16(entry)?;
        if tag == 0x0112 {
            let ty = read_u16(entry + 2)?;
            let val_count = read_u32(entry + 4)?;
            if ty == 3 && val_count >= 1 {
                return read_u16(entry + 8);
            }
        }
    }
    None
}

#[cfg(feature = "decode")]
fn apply_exif_orientation(img: RgbImage, orientation: u16) -> RgbImage {
    if orientation <= 1 || orientation > 8 {
        return img;
    }
    let w = img.width as usize;
    let h = img.height as usize;
    let src = &img.data;
    match orientation {
        2 => {
            // Flip horizontal
            let mut out = vec![0u8; src.len()];
            for y in 0..h {
                for x in 0..w {
                    let s = (y * w + x) * 3;
                    let d = (y * w + (w - 1 - x)) * 3;
                    out[d..d + 3].copy_from_slice(&src[s..s + 3]);
                }
            }
            RgbImage::new(img.width, img.height, out)
        }
        3 => {
            // Rotate 180
            let mut out = vec![0u8; src.len()];
            for y in 0..h {
                for x in 0..w {
                    let s = (y * w + x) * 3;
                    let d = ((h - 1 - y) * w + (w - 1 - x)) * 3;
                    out[d..d + 3].copy_from_slice(&src[s..s + 3]);
                }
            }
            RgbImage::new(img.width, img.height, out)
        }
        4 => {
            // Flip vertical
            let mut out = vec![0u8; src.len()];
            let stride = w * 3;
            for y in 0..h {
                let s = y * stride;
                let d = (h - 1 - y) * stride;
                out[d..d + stride].copy_from_slice(&src[s..s + stride]);
            }
            RgbImage::new(img.width, img.height, out)
        }
        5 => {
            // Transpose
            let mut out = vec![0u8; src.len()];
            for y in 0..h {
                for x in 0..w {
                    let s = (y * w + x) * 3;
                    let d = (x * h + y) * 3;
                    out[d..d + 3].copy_from_slice(&src[s..s + 3]);
                }
            }
            RgbImage::new(img.height, img.width, out)
        }
        6 => {
            // Rotate 90 CW
            let mut out = vec![0u8; src.len()];
            for y in 0..h {
                for x in 0..w {
                    let s = (y * w + x) * 3;
                    let d = (x * h + (h - 1 - y)) * 3;
                    out[d..d + 3].copy_from_slice(&src[s..s + 3]);
                }
            }
            RgbImage::new(img.height, img.width, out)
        }
        7 => {
            // Transverse
            let mut out = vec![0u8; src.len()];
            for y in 0..h {
                for x in 0..w {
                    let s = (y * w + x) * 3;
                    let d = ((w - 1 - x) * h + (h - 1 - y)) * 3;
                    out[d..d + 3].copy_from_slice(&src[s..s + 3]);
                }
            }
            RgbImage::new(img.height, img.width, out)
        }
        8 => {
            // Rotate 270 CW (90 CCW)
            let mut out = vec![0u8; src.len()];
            for y in 0..h {
                for x in 0..w {
                    let s = (y * w + x) * 3;
                    let d = ((w - 1 - x) * h + y) * 3;
                    out[d..d + 3].copy_from_slice(&src[s..s + 3]);
                }
            }
            RgbImage::new(img.height, img.width, out)
        }
        _ => img,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgba_to_rgb_rejects_oversized_dimensions() {
        let err = rgba_to_rgb((MAX_IMAGE_DIM as u32) + 1, 1, &[]).unwrap_err();
        assert_eq!(err.code(), "image_read_failed");

        let err = rgba_to_rgb(8000, 8000, &[]).unwrap_err();
        assert_eq!(err.code(), "image_read_failed");
    }
}
