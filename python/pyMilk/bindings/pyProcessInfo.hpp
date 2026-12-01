
#ifndef PYPROCESSINFO_H
#define PYPROCESSINFO_H

extern "C"
{
#include <signal.h>
#include <string.h>
#include "processinfo.h"
#include "processtools.h"
}

class pyProcessInfo
{
    PROCESSINFO *m_pinfo;
    int          m_fd;

  public:
    /**
    * @brief Construct a empty Process Info object
    *
    */
    pyProcessInfo() : m_pinfo(nullptr)
    {
    }

    /**
    * @brief Construct a new Process Info object
    *
    * @param pname : name of the Process Info object (human-readable)
    * @param CTRLval : control value to be externally written.
    *                 - 0: run                     (default)
    *                 - 1: pause
    *                 - 2: increment single step (will go back to 1)
    *                 - 3: exit loop
    */
    pyProcessInfo(const char *pname, int CTRLval)
    {
        create(pname, CTRLval);
    }

    /**
    * @brief Destroy the Process Info object
    *
    */
    int clean_exit()
    {
        if (m_pinfo != nullptr)
        {
            int ret = processinfo_cleanExit(m_pinfo);
            m_pinfo = nullptr;
            return ret;
        }
        return EXIT_FAILURE;
    }

    /**
    * @brief Send a signal to the process registered in this Process Info (its PID field)
    *
    * @param sig : signal to send (default SIGINT)
    * @return int : error code
    */
    int send_signal(int sig = SIGINT)
    {
        // PID <= 0 would make kill() signal a whole process group, or every process
        if (m_pinfo == nullptr || m_pinfo->PID <= 0)
        {
            return EXIT_FAILURE;
        }
        return kill(m_pinfo->PID, sig) == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
    }


    PROCESSINFO *operator->()
    {
        return m_pinfo;
    }

    /**
    * @brief Create Process Info object in shared memory
    *
    * The structure holds real-time information about a process, so its status can be monitored and controlled
    * See structure PROCESSINFO in CLLIcore.h for details
    *
    * @param pname : name of the Process Info object (human-readable)
    * @param CTRLval : control value to be externally written.
    *                 - 0: run                     (default)
    *                 - 1: pause
    *                 - 2: increment single step (will go back to 1)
    *                 - 3: exit loop
    * @return int : error code
    */
    int create(const char *pname, int CTRLval)
    {
        // if (m_pinfo != nullptr) {
        //   processinfo_cleanExit(m_pinfo);
        // }
        m_pinfo           = processinfo_shm_create(pname, CTRLval);
        m_pinfo->loopstat = 0; // loop initialization
        strcpy(m_pinfo->source_FUNCTION, "\0");
        strcpy(m_pinfo->source_FILE, "\0");
        m_pinfo->source_LINE = 0;
        strcpy(m_pinfo->description, "\0");
        writeMessage("initialization done");
        return EXIT_SUCCESS;
    }

    /**
    * @brief Link an existing Process Info object in shared memory
    *
    * The structure holds real-time information about a process, so its status can be monitored and controlled
    * See structure PROCESSINFO in CLLIcore.h for details
    *
    * @param pname : name of the Process Info object (human-readable)
    * @return int : error code
    */
    int link(const char *pname)
    {
        m_pinfo = processinfo_shm_link(pname, &m_fd);
        return EXIT_SUCCESS;
    }

    /**
    * @brief Close an existing Process Info object in shared memory
    *
    * @return int : error code
    */
    int close()
    {
        processinfo_shm_close(m_pinfo, m_fd);
        m_pinfo = nullptr;
        return EXIT_SUCCESS;
    }

    /**
    * @brief Write a message into a Process Info object
    *
    * @param message : message to write
    * @return int : error code
    */
    int writeMessage(const char *message)
    {
        if (m_pinfo != nullptr)
        {
            return processinfo_WriteMessage(m_pinfo, message);
        }
        return EXIT_FAILURE;
    };

    /**
    * @brief Define the start of the process (timing purpose)
    *
    * @return int : error code
    */
    int exec_start()
    {
        if ((m_pinfo != nullptr) && (m_pinfo->MeasureTiming == 1))
        {
            return processinfo_exec_start(m_pinfo);
        }
        return EXIT_FAILURE;
    };

    /**
    * @brief Define the end of the process (timing purpose)
    *
    * @return int : error code
    */
    int exec_end()
    {
        if ((m_pinfo != nullptr) && (m_pinfo->MeasureTiming == 1))
        {
            return processinfo_exec_end(m_pinfo);
        }
        return EXIT_FAILURE;
    };
};

#endif
