using System;
using System.IO;
using System.IO.Compression;
using System.Text;

namespace NN.Eva.Services
{
    /// <summary>
    /// Writing an RGB image as PNG (8 bits per channel, no transparency) without System.Drawing,
    /// which works on Windows only since .NET 6 and pulled extra packages into the library.
    /// The zlib stream is built by hand (header, DeflateStream, Adler-32): ZLibStream is missing in netstandard2.0
    /// </summary>
    internal static class PngWriter
    {
        private static readonly byte[] Signature = { 137, 80, 78, 71, 13, 10, 26, 10 };

        private static readonly uint[] CrcTable = CreateCrcTable();

        /// <summary>
        /// Writing the image to a file
        /// </summary>
        /// <param name="getPixel">Color of the pixel (x, y) as 0xRRGGBB (higher bits are ignored)</param>
        public static void Write(string path, int width, int height, Func<int, int, int> getPixel)
        {
            using (FileStream stream = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None))
            {
                Write(stream, width, height, getPixel);
            }
        }

        /// <summary>
        /// Writing the image to a stream (the stream is not closed)
        /// </summary>
        /// <param name="getPixel">Color of the pixel (x, y) as 0xRRGGBB (higher bits are ignored)</param>
        public static void Write(Stream stream, int width, int height, Func<int, int, int> getPixel)
        {
            if (width <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(width), width, "The width must be positive.");
            }

            if (height <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(height), height, "The height must be positive.");
            }

            stream.Write(Signature, 0, Signature.Length);

            byte[] header = new byte[13];
            WriteBigEndian(header, 0, (uint)width);
            WriteBigEndian(header, 4, (uint)height);
            header[8] = 8;  // bits per channel
            header[9] = 2;  // color type: RGB
            header[10] = 0; // compression: deflate
            header[11] = 0; // filtering: adaptive (every row uses the filter "None")
            header[12] = 0; // no interlacing
            WriteChunk(stream, "IHDR", header);

            WriteChunk(stream, "IDAT", Compress(GetScanlines(width, height, getPixel)));
            WriteChunk(stream, "IEND", Array.Empty<byte>());
        }

        /// <summary>
        /// Rows of the image: the filter byte 0 ("None"), then R, G, B of every pixel
        /// </summary>
        private static byte[] GetScanlines(int width, int height, Func<int, int, int> getPixel)
        {
            int rowLength = 1 + 3 * width;
            byte[] data = new byte[(long)rowLength * height];

            for (int y = 0; y < height; y++)
            {
                int offset = y * rowLength + 1;

                for (int x = 0; x < width; x++)
                {
                    int color = getPixel(x, y);

                    data[offset++] = (byte)(color >> 16);
                    data[offset++] = (byte)(color >> 8);
                    data[offset++] = (byte)color;
                }
            }

            return data;
        }

        /// <summary>
        /// zlib stream (RFC 1950): header, deflate data, Adler-32 of the uncompressed data
        /// </summary>
        private static byte[] Compress(byte[] data)
        {
            using (MemoryStream result = new MemoryStream())
            {
                // CMF: deflate with a 32 KB window; FLG: the default level, (CMF·256 + FLG) is a multiple of 31:
                result.WriteByte(0x78);
                result.WriteByte(0x9C);

                using (DeflateStream deflate = new DeflateStream(result, CompressionLevel.Optimal, true))
                {
                    deflate.Write(data, 0, data.Length);
                }

                byte[] adler = new byte[4];
                WriteBigEndian(adler, 0, Adler32(data));
                result.Write(adler, 0, adler.Length);

                return result.ToArray();
            }
        }

        private static void WriteChunk(Stream stream, string type, byte[] data)
        {
            byte[] typeBytes = Encoding.ASCII.GetBytes(type);
            byte[] buffer = new byte[4];

            WriteBigEndian(buffer, 0, (uint)data.Length);
            stream.Write(buffer, 0, 4);
            stream.Write(typeBytes, 0, typeBytes.Length);
            stream.Write(data, 0, data.Length);

            // The CRC covers the type and the data:
            uint crc = UpdateCrc(0xFFFFFFFF, typeBytes);
            crc = UpdateCrc(crc, data) ^ 0xFFFFFFFF;

            WriteBigEndian(buffer, 0, crc);
            stream.Write(buffer, 0, 4);
        }

        private static uint[] CreateCrcTable()
        {
            uint[] table = new uint[256];

            for (uint n = 0; n < table.Length; n++)
            {
                uint c = n;

                for (int k = 0; k < 8; k++)
                {
                    c = (c & 1) != 0 ? 0xEDB88320 ^ (c >> 1) : c >> 1;
                }

                table[n] = c;
            }

            return table;
        }

        /// <summary>
        /// CRC-32 of PNG chunks (ISO 3309); the initial value and the final XOR are 0xFFFFFFFF
        /// </summary>
        internal static uint UpdateCrc(uint crc, byte[] data)
        {
            for (int i = 0; i < data.Length; i++)
            {
                crc = CrcTable[(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
            }

            return crc;
        }

        internal static uint Adler32(byte[] data)
        {
            const uint Modulus = 65521;

            uint a = 1;
            uint b = 0;

            for (int i = 0; i < data.Length; i++)
            {
                a = (a + data[i]) % Modulus;
                b = (b + a) % Modulus;
            }

            return (b << 16) | a;
        }

        private static void WriteBigEndian(byte[] buffer, int offset, uint value)
        {
            buffer[offset] = (byte)(value >> 24);
            buffer[offset + 1] = (byte)(value >> 16);
            buffer[offset + 2] = (byte)(value >> 8);
            buffer[offset + 3] = (byte)value;
        }
    }
}
