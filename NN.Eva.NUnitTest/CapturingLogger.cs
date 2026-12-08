using System;
using System.Collections.Generic;
using System.Linq;
using Microsoft.Extensions.Logging;
using NN.Eva.Services;

namespace NN.Eva.NUnitTest
{
    /// <summary>
    /// ILogger of the tests: receives the messages of the library while it is Logger.Target.
    /// Capture() sets it, Dispose() restores the previous target
    /// </summary>
    internal sealed class CapturingLogger : ILogger, IDisposable
    {
        internal sealed class Entry
        {
            public LogLevel Level { get; set; }

            public EventId EventId { get; set; }

            public string Message { get; set; } = string.Empty;

            public Exception? Exception { get; set; }
        }

        private readonly object _sync = new object();

        private readonly List<Entry> _entries = new List<Entry>();

        private readonly ILogger _previousTarget;

        private CapturingLogger()
        {
            _previousTarget = Logger.Target;
        }

        public static CapturingLogger Capture()
        {
            var logger = new CapturingLogger();
            Logger.Target = logger;
            return logger;
        }

        public void Dispose()
        {
            Logger.Target = _previousTarget;
        }

        public List<Entry> Entries
        {
            get
            {
                lock (_sync)
                {
                    return _entries.ToList();
                }
            }
        }

        public List<Entry> Errors => Entries.Where(e => e.Level == LogLevel.Error).ToList();

        public List<Entry> Warnings => Entries.Where(e => e.Level == LogLevel.Warning).ToList();

        public List<Entry> ErrorsOfType(Models.ErrorType errorType)
        {
            return Errors.Where(e => e.EventId.Id == 1000 + (int)errorType).ToList();
        }

        public void Log<TState>(LogLevel logLevel, EventId eventId, TState state, Exception exception, Func<TState, Exception, string> formatter)
        {
            lock (_sync)
            {
                _entries.Add(new Entry { Level = logLevel, EventId = eventId, Message = formatter(state, exception), Exception = exception });
            }
        }

        public bool IsEnabled(LogLevel logLevel)
        {
            return true;
        }

        public IDisposable? BeginScope<TState>(TState state)
        {
            return null;
        }
    }
}
