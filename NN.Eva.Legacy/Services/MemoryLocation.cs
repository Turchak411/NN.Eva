using System;
using System.IO;

namespace NN.Eva.Services
{
    /// <summary>
    /// Memory folder of one network (or RL-agent) and the paths of its memory files.
    /// Every network keeps its own instance, so several networks can work in one process
    /// (before, all of them used the global FileManager.MemoryFolderPath of the last created network)
    /// </summary>
    internal sealed class MemoryLocation
    {
        public const string DefaultFolderPath = "Memory";

        public const string DefaultClearMemoryFileName = "memoryClear.txt";

        public const string NetworkMemoryFileName = "memory.txt";

        private const string ClearMemoryFolderName = ".clear";

        public MemoryLocation(string folderPath, string clearMemoryFileName = DefaultClearMemoryFileName)
        {
            if (string.IsNullOrWhiteSpace(folderPath))
            {
                throw new ArgumentException("Memory folder path is empty.", nameof(folderPath));
            }

            if (string.IsNullOrWhiteSpace(clearMemoryFileName))
            {
                throw new ArgumentException("Clear memory file name is empty.", nameof(clearMemoryFileName));
            }

            FolderPath = folderPath;
            ClearMemoryFileName = clearMemoryFileName;
        }

        /// <summary>
        /// Folder of the network's memory
        /// </summary>
        public string FolderPath { get; }

        /// <summary>
        /// Name of the clear (generated) memory file in the ".clear" subfolder
        /// </summary>
        public string ClearMemoryFileName { get; }

        public string ClearMemoryFolderPath => Path.Combine(FolderPath, ClearMemoryFolderName);

        public string ClearMemoryFilePath => Path.Combine(ClearMemoryFolderPath, ClearMemoryFileName);

        /// <summary>
        /// The network's memory file: it is loaded on creating and overwritten after training
        /// </summary>
        public string NetworkMemoryFilePath => GetFilePath(NetworkMemoryFileName);

        /// <summary>
        /// Path of a file in the memory folder
        /// </summary>
        public string GetFilePath(string memoryFileName)
        {
            return Path.Combine(FolderPath, memoryFileName);
        }

        /// <summary>
        /// Whether the folder is this memory folder ("Memory", "./Memory/" and the full path are the same folder)
        /// </summary>
        public bool IsSameFolder(string folderPath)
        {
            if (string.IsNullOrWhiteSpace(folderPath))
            {
                return false;
            }

            try
            {
                // Case is ignored: on Windows and macOS file systems are case-insensitive by default,
                // and here the result only decides whether to show a warning
                return string.Equals(GetNormalizedFullPath(FolderPath), GetNormalizedFullPath(folderPath), StringComparison.OrdinalIgnoreCase);
            }
            catch (Exception ex) when (ex is ArgumentException || ex is NotSupportedException || ex is PathTooLongException)
            {
                return false;
            }
        }

        /// <summary>
        /// Whether the file is the network's memory file of this folder
        /// </summary>
        public bool IsNetworkMemoryFile(string filePath)
        {
            if (string.IsNullOrWhiteSpace(filePath))
            {
                return false;
            }

            try
            {
                // Case is ignored as in IsSameFolder: a wrong "yes" on a case-sensitive file system
                // only reloads the network from its own memory file
                return string.Equals(GetNormalizedFullPath(NetworkMemoryFilePath), GetNormalizedFullPath(filePath), StringComparison.OrdinalIgnoreCase);
            }
            catch (Exception ex) when (ex is ArgumentException || ex is NotSupportedException || ex is PathTooLongException)
            {
                return false;
            }
        }

        /// <summary>
        /// The first folder of the path named as a Guid ("Users/{userId}/Memory"), or Guid.Empty.
        /// Both separators are accepted: '\' is a separator on Windows only, but users write it in paths there
        /// </summary>
        public static Guid ParseUserId(string memoryFolder)
        {
            foreach (string folderName in memoryFolder.Split('/', '\\'))
            {
                if (Guid.TryParse(folderName, out Guid userId))
                {
                    return userId;
                }
            }

            return Guid.Empty;
        }

        private static string GetNormalizedFullPath(string path)
        {
            return Path.GetFullPath(path).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        }
    }
}
