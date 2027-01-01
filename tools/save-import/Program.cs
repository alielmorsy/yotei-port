using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

internal static class Program
{
    const string Title = "Yōtei Save Import";

    [STAThread]
    static void Main(string[] args)
    {
        Application.EnableVisualStyles();
        try
        {
            using var zip = new OpenFileDialog
            {
                Title = "Open a decrypted Yōtei save export",
                Filter = "Decrypted PS5 save (*.zip)|*.zip",
                RestoreDirectory = true
            };
            string file;
            if (args.Length == 1) file = Path.GetFullPath(args[0]);
            else if (zip.ShowDialog() == DialogResult.OK) file = zip.FileName;
            else return;

            string root = AppContext.BaseDirectory;
            if (!Importer.IsRoot(root))
            {
                using var app = new OpenFileDialog
                {
                    Title = "Select YoteiLauncher.exe or kyty_emulator.exe in the public build folder",
                    Filter = "Yōtei emulator|YoteiLauncher.exe;kyty_emulator.exe",
                    RestoreDirectory = true
                };
                if (app.ShowDialog() != DialogResult.OK) return;
                root = Path.GetDirectoryName(app.FileName)!;
            }

            string target = Path.Combine(root, "_SaveData", Importer.Title);
            string prompt = $"Import {Path.GetFileName(file)} into\n{target}?\n\n" +
                "This replaces all Yōtei slots. Existing progress is backed up in _SaveImportBackups.";
            if (MessageBox.Show(prompt, Title, MessageBoxButtons.YesNo, MessageBoxIcon.Question,
                MessageBoxDefaultButton.Button2) != DialogResult.Yes) return;

            if (Process.GetProcessesByName("kyty_emulator").Length != 0 ||
                Process.GetProcessesByName("YoteiLauncher").Length != 0)
                throw new InvalidOperationException("Close the game and launcher before importing.");
            var backup = Importer.Install(file, root);
            MessageBox.Show("Imported into\n" + target + (backup == null ? "" : "\n\nPrevious save\n" + backup),
                Title, MessageBoxButtons.OK, MessageBoxIcon.Information);
        }
        catch (Exception ex)
        {
            MessageBox.Show(ex.Message, Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
    }
}
